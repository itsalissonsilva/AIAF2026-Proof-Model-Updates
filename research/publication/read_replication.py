"""Out-of-sample query fits and substitutions on the layer 22 raw attention tensor."""
import time
import math
import string
from contextlib import contextmanager

import numpy as np
import torch

from mechanism import (NAMES, WORDS, REV, init, tid, emit, pack, native, batches, l2norm)
from mechanism_train import task
from mech_query import fit, capture, adapter, observe
from mech_extension import extra
from mech_design import test_rows

SEEDS = [6101,6131,6173,6203,6257,6301,6353,6397]
OLD = [68,71,80,294]
H,C = 12,13


def prompts(tok,list_seed=646413):
    names = list(dict.fromkeys(x for x in NAMES.split() if len(tok.encode(" "+x,add_special_tokens=False))==1))[28:]
    rng = np.random.default_rng(list_seed)
    rows = []
    for noun,opts in [("letter",string.ascii_uppercase),("color",WORDS.split())]:
        values = [v for v in opts if len(tok.encode(" "+v,add_special_tokens=False))==1]
        for count in (4,8):
            for _ in range(24):
                keys = rng.choice(names,count,replace=False).tolist()
                vals = rng.choice(values,count,replace=False).tolist()
                a,b = rng.choice(count,2,replace=False).tolist()
                draw = len(rows)//6
                for swap in (0,1):
                    if swap:
                        vals[a],vals[b] = vals[b],vals[a]
                    prose = " ".join(f"{k} picked {v}." for k,v in zip(keys,vals))
                    compact = " | ".join(f"{k} = {v}" for k,v in zip(keys,vals))
                    question = f"Which {noun} did {keys[a]} pick?"
                    texts = [f"Each person picked a different {noun}. {prose}\nAccording to this list, {keys[a]} picked",
                             f"{prose}\n{question}\n{keys[a]} picked",
                             f"List of choices ({noun})\n{compact}\nLookup for {keys[a]} ="]
                    for style,text in enumerate(texts):
                        ids = tok.encode(text,add_special_tokens=False)
                        t,r = tid(tok," "+vals[a]),tid(tok," "+vals[b])
                        assert ids+[t]==tok.encode(text+" "+vals[a],add_special_tokens=False)
                        rows.append(dict(draw=draw,swap=swap,style=style,noun=noun,n=count,text=text,
                                         answer=vals[a],other=vals[b],ids=ids,target=t,rival=r))
    assert len(rows)==576 and len(set(r["text"] for r in rows+extra(tok)+test_rows(tok)))==1600
    return rows


@torch.no_grad()
def cache(body,rows):
    result = []
    def before(module,inputs,output):
        result.append(inputs[0].clone())
    hook = body.layers[22].input_layernorm.register_forward_hook(before)
    out = []
    try:
        for ix,ids in batches(rows,24):
            body(input_ids=ids,use_cache=False)
            out.append((ix,result.pop()))
    finally:
        hook.remove()
    return out


@contextmanager
def raw_read(body,remove,state,src=None,mode="all"):
    m = body.layers[22].linear_attn
    original = m.chunk_gated_delta_rule
    def read(q,k,v,**kw):
        kw["output_final_state"] = True
        raw,memory = original(q,k,v,**kw)
        amp = l2norm(q[:,-1],dim=-1,eps=1e-6)[:,H,C]/math.sqrt(q.shape[-1])
        term = amp[:,None]*memory[:,H,C]
        state.update(amp=amp,term=term,raw=raw)
        out = raw.clone()
        if src is not None:
            if mode=="past":
                out[:,-1] = src["raw"][:,-1]
            elif mode=="last":
                out[:,:-1] = src["raw"][:,:-1]
            elif mode=="head":
                out.copy_(src["raw"])
                out[:,-1,H] = raw[:,-1,H]
            elif mode in ("rest","read"):
                out.copy_(src["raw"])
                if mode=="read":
                    out[:,-1,H] += term-src["term"]
                else:
                    out[:,-1,H] = raw[:,-1,H]-term+src["term"]
                    term = src["term"]
            elif mode=="others":
                out[:,:-1] = src["raw"][:,:-1]
                out[:,-1,H] = src["raw"][:,-1,H]
            else:
                raise ValueError(mode)
            if mode in ("past","others"):
                term = src["term"]
        if remove:
            out[:,-1,H] -= term
        return out,memory
    m.chunk_gated_delta_rule = read
    try:
        yield
    finally:
        m.chunk_gated_delta_rule = original


@torch.no_grad()
def evaluate(body,head,rows,blocks,mode="all",donors=None,save_raw=False):
    table = [None]*len(rows)
    saved = []
    for block,(ix,x) in enumerate(blocks):
        ids = torch.arange(len(ix),device=x.device)
        pos = torch.arange(x.shape[1],device=x.device).view(1,1,-1).expand(3,len(ix),-1)
        pe = body.rotary_emb(x,pos)
        def run(remove):
            state = {}
            with raw_read(body,remove,state,None if donors is None else donors[block],mode):
                hidden=x
                for layer in body.layers[22:]:
                    hidden=layer(hidden,position_embeddings=pe,attention_mask=None)
            vector=body.norm(hidden[:,-1])
            logits=vector@head.T
            m=logits[ids,[rows[j]["target"] for j in ix]]-logits[ids,[rows[j]["rival"] for j in ix]]
            top=logits.topk(2,dim=-1)
            return state,m,top.indices[:,0],top.values[:,0]-top.values[:,1]
        ref,m,w,g=run(False)
        _,n,_,_=run(True)
        if save_raw:
            saved.append(ref)
        for j,items in zip(ix,zip(w.tolist(),g.tolist(),m.tolist(),n.tolist(),ref["amp"].tolist())):
            table[j]=items
    return table,saved


def direct(body,head,rows):
    res=observe(body,head,rows,(H,native()[H,:,C].contiguous()),True)
    return list(zip(*(res[k] for k in ("winner","gap","margin","ablated","amplitude"))))


def check(body,head,rows,factors,keys,extra_modes=()):
    sub = [rows[i] for i in keys]
    sample = cache(body,sub)
    base = direct(body,head,sub)
    base_cache,saved = evaluate(body,head,sub,sample,save_raw=True)
    m = body.layers[22].linear_attn
    w = m.in_proj_qkv.weight[:m.key_dim]
    old = w.clone()
    try:
        w.add_(factors[1]@factors[0])
        post=direct(body,head,sub)
        rec = dict(ids=keys,base=base,post=post,cached=base_cache)
        rec["merged"]=evaluate(body,head,sub,sample)[0]
        for mode in ("past","last","head","others")+extra_modes:
            rec[mode]=evaluate(body,head,sub,sample,mode,saved)[0]
    finally:
        w.copy_(old)
    return rec


def main():
    start=time.monotonic()
    tok,body,head=init()
    sets,labelhead=task(tok,body,head,return_tokens=True)
    groups={k:capture(body,x) for k,x in sets.items()}
    rows=prompts(tok)
    blocks=cache(body,rows)
    base,_=evaluate(body,head,rows,blocks)
    emit("META",dict(mode="read_replication",revision=REV,seeds=SEEDS,channel=[22,H,C],
                     labels=groups["test"]["target"].tolist()))
    pack("prompts",[{k:v for k,v in r.items() if k!="ids"} for r in rows])
    pack("base",base)
    f,info=fit(body,labelhead,groups,3881)
    pack("previous",dict(sha256=info["sha256"],**check(body,head,extra(tok),f,OLD)))
    for seed in SEEDS:
        f,info=fit(body,labelhead,groups,seed)
        emit("FIT",info)
        with adapter(body,f):
            result,_=evaluate(body,head,rows,blocks)
        candidates=[]
        for i,(a,b) in enumerate(zip(base,result)):
            x,y=a[2]-a[3],b[2]-b[3]
            if a[0]==b[0]==rows[i]["target"] and x*y<0 and min(abs(x),abs(y))>=.049:
                candidates.append(i)
        # Include threshold neighbours and an outcome-independent control per style.
        ids=sorted(set(candidates+[0,1,2,303,304,305]))
        rec=check(body,head,rows,f,ids)
        pack(str(seed),dict(predictions=result,replay=rec))
        print("CHECK",seed,len(candidates),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
