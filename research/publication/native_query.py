"""Select and replay native query fits on the two 24-layer Qwen3.5 models."""
import base64
import hashlib
import io
import math
import time
from contextlib import contextmanager

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

import mechanism as mech
from mechanism import pack,emit,l2norm,batches
from mechanism_train import task,SST_REV
from mech_query import adapter,capture,predict,all_scores
from read_replication import prompts,cache

MODELS={"small":(mech.MODEL,mech.REV),
        "large":("Qwen/Qwen3.5-2B","15852e8c16360a2fea060d615a32b45270f8a8fc")}
STEPS=(2,4,8,12,16,20,24,32,48,64)
OLD=12*128+13


def initialize(size):
    mech.MODEL,mech.REV=MODELS[size]
    tok,body,head=mech.init()
    assert len(body.layers)==24 and body.layers[22].linear_attn.num_v_heads==16
    return tok,body,head


def dataset(tok,body,head):
    rows,labels=task(tok,body,head,True)
    used={tuple(x[0]) for part in rows.values() for x in part}
    known={x[2] for part in rows.values() for x in part}
    resp=requests.get(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REV}/default/sst2-validation.parquet",timeout=90)
    resp.raise_for_status()
    frame=pq.read_table(io.BytesIO(resp.content)).to_pydict()
    rng=np.random.default_rng(89231)
    rows["fresh"]=[]
    for label in (0,1):
        for i in rng.permutation(np.flatnonzero(np.asarray(frame["label"])==label)):
            key=f"validation/{i}"
            text=" ".join(frame["sentence"][i].split())
            ids=tok.encode("Classify the sentiment of this movie review. Answer using the label code A or B.\nReview: "+text+"\nLabel:",add_special_tokens=False)
            if key in known or tuple(ids) in used or len(ids)>80: continue
            rows["fresh"].append((ids,label,key))
            used.add(tuple(ids))
            if len(rows["fresh"])==160*(label+1): break
    assert len(rows["fresh"])==320
    groups={k:capture(body,v) for k,v in rows.items()}
    pack("task",{k:[[x[2],x[1],hashlib.sha256(np.array(x[0],dtype="<i4").tobytes()).hexdigest()] for x in v]
                 for k,v in rows.items()})
    return groups,labels


def factor_bytes(pair):
    return b"".join(x.detach().cpu().numpy().astype("<f4").tobytes() for x in pair)


def digest(pair):
    return hashlib.sha256(factor_bytes(pair)).hexdigest()


@torch.no_grad()
def utility(body,labelhead,groups):
    return {part:all_scores(body,labelhead,groups[part]).argmax(1).tolist() for part in ("test","fresh")}


def train(body,head,groups,seed,rank,lr,steps=STEPS,inspect32=None):
    tr,dev=groups["train"],groups["dev"]
    rng=torch.Generator().manual_seed(seed)
    a=torch.nn.Parameter((torch.randn(rank,tr["x"].shape[-1],generator=rng)*.02).cuda())
    b=torch.nn.Parameter(torch.zeros(body.layers[22].linear_attn.key_dim,rank,device="cuda"))
    opt=torch.optim.AdamW([a,b],lr=lr,weight_decay=0.)
    best=None
    grid=[]
    for step in range(1,max(steps)+1):
        ix=torch.randperm(len(tr["last"]),generator=rng)[:16].cuda()
        opt.zero_grad(set_to_none=True)
        with adapter(body,(a,b)):
            logits=predict(body,head,tr,ix)
            F.cross_entropy(logits,tr["target"][ix]).backward()
        opt.step()
        if step in steps:
            with adapter(body,(a,b)):
                val=all_scores(body,head,dev)
            good=int((val.argmax(1)==dev["target"]).sum())
            ce=float(F.cross_entropy(val,dev["target"]))
            grid.append([step,good,ce,digest((a,b))])
            if step==32 and inspect32 is not None:
                inspect32((a,b))
            key=(-good,ce,step)
            if best is None or key<best[0]:
                best=key,grid[-1],(a.detach().clone(),b.detach().clone())
    _,choice,pair=best
    assert digest(pair)==choice[-1]
    with adapter(body,pair):
        preds=utility(body,head,groups)
    return pair,dict(seed=seed,rank=rank,lr=lr,choice=choice,grid=grid,accuracy=preds,
                         norm=float((pair[1].double()@pair[0].double()).norm()))


def coordinates(tok,body,head):
    rows=sum((mech.prompts(tok,"discovery",s,16) for s in (0,1)),[])
    terms=mech.scores(body,head,rows)
    scores=mech.rank_units(terms,mech.native()).flatten()
    return [OLD]+[i for i in scores.argsort(descending=True).tolist() if i!=OLD][:63],scores.tolist()


@contextmanager
def readout(body,saved,units=None,donor=None,replace=None,ablate=False):
    module=body.layers[22].linear_attn
    original=module.chunk_gated_delta_rule
    def callback(q,k,v,**kw):
        assert kw["initial_state"] is None and kw["use_qk_l2norm_in_kernel"]
        kw["output_final_state"]=True
        raw,state=original(q,k,v,**kw)
        query=l2norm(q[:,-1],dim=-1,eps=1e-6)/math.sqrt(q.shape[-1])
        saved.update(raw=raw[:,-1].clone(),state=state,query=query,
                     error=float(((query.unsqueeze(-1)*state).sum(2)-raw[:,-1]).abs().max()))
        if units is not None:
            i=torch.arange(len(q),device=q.device)
            h,c=units//128,units%128
            t=query[i,h,c,None]*state[i,h,c]
            saved.update(term=t,amp=query[i,h,c])
            raw=raw.clone()
            if replace=="read":
                raw[i,-1,h]+=donor["term"]-t
                t=donor["term"]
            elif replace=="rest":
                raw[i,-1,h]=donor["raw"][i,h]-donor["term"]+t
            if ablate:
                raw[i,-1,h]-=t
        return raw,state
    module.chunk_gated_delta_rule=callback
    try: yield
    finally: module.chunk_gated_delta_rule=original


def rotary(body,x):
    pos=torch.arange(x.shape[1],device=x.device).view(1,1,-1).expand(3,len(x),-1)
    return body.rotary_emb(x,pos)


@torch.no_grad()
def many(body,head,rows,blocks,units):
    # Prefix keys and values in the last layer stay fixed under final-token ablations.
    m=body.layers[22].linear_attn
    pen,last=body.layers[22:]
    att=last.self_attn
    ds=att.head_dim
    unit=torch.tensor(units,device="cuda")
    n=len(unit)
    results=[None]*len(rows)
    err=0.
    recon=0.
    for ix,x in blocks:
        b,t,d=x.shape
        pe=rotary(body,x)
        st={}
        def hook(_,args,out):
            st["z"]=args[1].reshape(b,t,16,128)[:,-1].clone()
        hdl=m.norm.register_forward_hook(hook)
        try:
            with readout(body,st):
                penout=pen(x,position_embeddings=pe,attention_mask=None)
        finally:
            hdl.remove()
        end=last(penout,position_embeddings=pe,attention_mask=None)
        ref=body.norm(end[:,-1])
        top=(ref@head.T).topk(2)
        diff=head[[rows[i]["target"] for i in ix]]-head[[rows[i]["rival"] for i in ix]]
        margin=(ref*diff).sum(-1)
        recon=max(recon,st["error"])
        # Index 0 is the unchanged path, used for a per-batch error check.
        raw=st["raw"][:,None].expand(b,n+1,16,128).clone()
        un=unit//128
        co=unit%128
        idx=torch.arange(n,device=x.device)
        raw[:,idx+1,un]-=st["query"][:,un,co,None]*st["state"][:,un,co]
        z=st["z"][:,None].expand_as(raw)
        norm=m.norm(raw.reshape(-1,128),z.reshape(-1,128)).view(b,n+1,-1)
        a=x[:,-1:]+m.out_proj(norm)
        a=a+pen.mlp(pen.post_attention_layernorm(a))
        # Last-layer rotary positions for the unchanged prefix and the n+1 alternatives.
        u=last.input_layernorm(torch.cat([penout[:,:-1],a],1))
        keys=att.k_norm(att.k_proj(u).view(b,t+n,-1,ds)).transpose(1,2)
        vals=att.v_proj(u).view(b,t+n,-1,ds).transpose(1,2)
        q,g=att.q_proj(u[:,t-1:]).view(b,n+1,-1,2*ds).chunk(2,-1)
        q=att.q_norm(q).transpose(1,2)
        cs=[torch.cat([v[:,:-1],v[:,-1:].expand(-1,n+1,-1)],1) for v in pe]
        _,keys=apply_rotary_pos_emb(keys,keys,*cs)
        q,_=apply_rotary_pos_emb(q,q,*[v[:,t-1:] for v in cs])
        keys,vals=[v.repeat_interleave(att.num_key_value_groups,dim=1) for v in (keys,vals)]
        left=q@keys[:,:,:t-1].transpose(-1,-2)
        right=(q*keys[:,:,t-1:]).sum(-1,keepdim=True)
        p=(torch.cat([left,right],-1)*att.scaling).softmax(-1)
        mix=p[:,:,:,:-1]@vals[:,:,:t-1]+p[:,:,:,-1:]*vals[:,:,t-1:]
        o=att.o_proj((mix.transpose(1,2)*g.sigmoid()).reshape(b,n+1,-1))
        y=a+o
        y=body.norm(y+last.mlp(last.post_attention_layernorm(y)))
        allm=(y*diff[:,None]).sum(-1)
        err=max(err,float((allm[:,0]-margin).abs().max()))
        out=torch.cat([top.indices[:,:1].float(),top.values[:,:1]-top.values[:,1:],margin[:,None],allm[:,1:]],1)
        for i,row in zip(ix,out.tolist()):
            row[0]=int(row[0])
            results[i]=row
    assert err<.002 and recon<.0001,(err,recon)
    return dict(values=results,error=err,recon=recon)


@contextmanager
def merged(body,factors):
    m=body.layers[22].linear_attn
    w=m.in_proj_qkv.weight[:m.key_dim]
    old=w.clone()
    try:
        w.add_(factors[1]@factors[0])
        yield
    finally:
        w.copy_(old)


@torch.no_grad()
def replay(body,head,rows,pair,ids):
    sample=[rows[i] for i,j in ids]
    results=[None]*len(sample)
    for ix,tokens in batches(sample,10):
        u=torch.tensor([ids[i][1] for i in ix],device="cuda")
        diff=head[[sample[i]["target"] for i in ix]]-head[[sample[i]["rival"] for i in ix]]
        def run(remove,donor=None,mode=None):
            st={}
            with readout(body,st,u,donor,mode,remove):
                end=body(input_ids=tokens,use_cache=False).last_hidden_state[:,-1]
            margin=(end*diff).sum(1)
            if remove: return margin
            top=(end@head.T).topk(2)
            return st,margin,top.indices[:,0],top.values[:,0]-top.values[:,1]
        def both(donor=None,mode=None):
            s,a,w,g=run(False,donor,mode)
            b=run(True,donor,mode)
            return s,torch.stack((w.float(),g,a,b,s["amp"]),1).tolist()
        _,base=both()
        with merged(body,pair):
            donor,post=both()
        _,read=both(donor,"read")
        _,rest=both(donor,"rest")
        for i,q in zip(ix,zip(base,post,read,rest)):
            results[i]=[ids[i],*q]
    return results


def candidates(base,current,units,rows):
    keys={(0,units[0]),(1,units[1]),(2,units[-1])}
    for i,(a,b) in enumerate(zip(base["values"],current["values"])):
        if a[0]!=rows[i]["target"] or b[0]!=a[0]: continue
        for j,u in enumerate(units):
            x,y=a[2]-a[j+3],b[2]-b[j+3]
            if x*y<0 and min(abs(x),abs(y))>=.048:
                keys.add((i,u))
    return sorted(keys)


def main(size,mode,seeds=range(9011,9019),list_seed=112901,ranks=((4,.006),(16,.003)),fixed=None,audit=False):
    start=time.monotonic()
    tok,body,head=initialize(size)
    data,labelhead=dataset(tok,body,head)
    rows=prompts(tok,list_seed)
    units,rankings=coordinates(tok,body,head)
    if fixed is not None:
        units=fixed
    emit("META",dict(mode=mode,model=mech.MODEL,rev=mech.REV,seeds=list(seeds),ranks=ranks,units=units,
                     list_seed=list_seed,steps=STEPS,torch=torch.__version__,width=head.shape[1]))
    pack("scores",rankings)
    pack("prompts",[{k:v for k,v in p.items() if k!="ids"} for p in rows])
    pack("base_task",utility(body,labelhead,data))
    if audit:
        from native_verify import sentiment_full,recurrence
        pack("base_direct",sentiment_full(body,labelhead,data))
    blocks=cache(body,rows)
    base=many(body,head,rows,blocks,units)
    pack("base",base)
    print("PANEL",base["error"],base["recon"],time.monotonic()-start,flush=True)
    for seed in seeds:
        for rank,lr in ranks:
            key=f"{seed}/{rank}"
            pair,info=train(body,labelhead,data,seed,rank,lr)
            emit("FIT",info)
            pack(key+"/weights",base64.b64encode(factor_bytes(pair)).decode())
            with adapter(body,pair):
                test=many(body,head,rows,blocks,units)
            ids=candidates(base,test,units,rows)
            replays=replay(body,head,rows,pair,ids)
            if audit:
                pack(key+"/direct",dict(task=sentiment_full(body,labelhead,data,pair),
                                         recurrence=recurrence(body,head,rows,pair,ids)))
            print("FITCHECK",key,info["choice"][:2],info["norm"],len(ids)-3,test["error"],round(time.monotonic()-start),flush=True)
            pack(key,dict(**test,replay=replays))
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))
