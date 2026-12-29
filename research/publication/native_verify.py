"""Independent direct replay utilities for the replication."""
import math
import torch
from mechanism import batches,torch_recurrent_gated_delta_rule
from native_query import merged


@torch.no_grad()
def sentiment_full(body,head,groups,pair=None,parts=("test","fresh")):
    def predict():
        rows={}
        for part in parts:
            sample=groups[part]
            labels=[]
            for off in range(0,len(sample["ids"]),16):
                ids=sample["ids"][off:off+16]
                y=body(input_ids=ids,use_cache=False).last_hidden_state
                last=sample["last"][off:off+16]
                values=y[torch.arange(len(ids),device="cuda"),last]@head.T
                labels.extend(values.argmax(1).tolist())
            rows[part]=labels
        return rows
    if pair is None:
        return predict()
    with merged(body,pair):
        return predict()


@torch.no_grad()
def recurrence(body,head,rows,pair,keys):
    """Cross-check the ablation with the sequential recurrence and vocabulary logits."""
    m=body.layers[22].linear_attn
    old=m.chunk_gated_delta_rule
    records=[None]*len(keys)
    for ix,tok in batches([rows[i] for i,u in keys],12):
        unit=torch.tensor([keys[i][1] for i in ix],device="cuda")
        h,c=unit//128,unit%128
        ids=torch.arange(len(ix),device="cuda")
        target=[rows[keys[i][0]]["target"] for i in ix]
        rival=[rows[keys[i][0]]["rival"] for i in ix]
        def measure(remove):
            diag=[]
            def run(q,k,v,**kw):
                kw["output_final_state"]=True
                raw,s=old(q,k,v,**kw)
                seq,ss=torch_recurrent_gated_delta_rule(q,k,v,**kw)
                diag.append(float((seq[:,-1]-raw[:,-1]).abs().max()))
                diag.append(float((ss-s).abs().max()))
                if remove:
                    u=q[ids,-1,h].float()
                    v=ss[ids,h,c]
                    amp=u[ids,c]*torch.rsqrt((u*u).sum(-1)+1e-6)/math.sqrt(q.shape[-1])
                    raw=raw.clone()
                    raw[ids,-1,h]-=amp[:,None]*v
                return raw,s
            m.chunk_gated_delta_rule=run
            try:
                hidden=body(input_ids=tok,use_cache=False).last_hidden_state[:,-1]
            finally:
                m.chunk_gated_delta_rule=old
            logits=hidden@head.T
            margin=logits[ids,target]-logits[ids,rival]
            return logits.argmax(1),margin,diag
        def both():
            w,x,err=measure(False)
            u,y,_=measure(True)
            return [[a,b,c,d,*err] for a,b,c,d in zip(w.tolist(),u.tolist(),x.tolist(),y.tolist())]
        base=both()
        with merged(body,pair):
            post=both()
        for i,a,b in zip(ix,base,post,strict=True):
            records[i]=[keys[i],a,b]
    return records
