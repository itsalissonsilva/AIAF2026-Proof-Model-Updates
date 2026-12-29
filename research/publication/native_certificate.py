"""Endpoint witnesses for selected, unscaled query fits. No interpolation."""
import math
import time
import numpy as np
import torch
from native_query import initialize,dataset,digest,train,prompts,readout,merged,batches,emit,pack,MODELS
from mech_cert import lift,Z


def quantize(x):
    # The input is a binary32 number or an exactly representable product of two.
    mx=float(x.abs().max())
    assert math.isfinite(mx) and mx>0
    shift=21-math.frexp(mx)[1]
    a=torch.round(x*(2.**shift))
    bound=int(a.abs().max())
    assert 0<bound<=1<<21
    return a,shift,bound


@torch.no_grad()
def prove(body,head,vocab,sample,pair,queries):
    mod=body.layers[22].linear_attn
    assert mod.in_proj_qkv.bias is None and mod.conv1d.bias is None
    gain=(1.+body.norm.weight.float()).double()
    iq,qs,qmax=vocab
    width=head.shape[1]
    assert width<=2048
    answers=[None]*len(queries)
    for ids,tokens in batches([sample[i] for i,u in queries],10):
        units=torch.tensor([queries[i][1] for i in ids],device="cuda")
        target=torch.tensor([sample[queries[i][0]]["target"] for i in ids],device="cuda")
        rival=torch.tensor([sample[queries[i][0]]["rival"] for i in ids],device="cuda")
        w=(lift(head[target])-lift(head[rival]))*lift(gain)
        def one(removed):
            state={}
            def before(m,args):
                state["x"]=args[0][:,-mod.conv1d.weight.shape[-1]:]
            def last(m,args):
                state["y"]=args[0][:,-1]
            handles=[mod.in_proj_qkv.register_forward_pre_hook(before),
                     body.norm.register_forward_pre_hook(last)]
            try:
                with readout(body,state,units,ablate=removed):
                    body(input_ids=tokens,use_cache=False)
            finally:
                for h in handles: h.remove()
            return state
        base,removed=one(False),one(True)
        row=lift(mod.in_proj_qkv.weight[units])
        filt=lift(mod.conv1d.weight[units,0])
        v=(lift(base["x"])*filt[:,:,None]).sum(1)
        a=lift(pair[0])
        b=lift(pair[1][units])
        projected=v@a.T
        nominal=(v*row).sum(1)
        delta=(projected*b).sum(1)
        with merged(body,pair):
            direct=lift(mod.in_proj_qkv.weight[units])
            post,ablated=one(False),one(True)
        actual=(v*direct).sum(1)
        assert torch.equal(base["x"],post["x"]) and torch.equal(base["state"],post["state"])
        plane=base["state"][torch.arange(len(ids),device="cuda"),units//128,units%128]
        assert (plane.abs().amax(1)>0).all()
        ob=[]
        for st in [base,removed,post,ablated]:
            y=lift(st["y"])
            numer=(y*w).sum(1)
            norm=(y*y).sum(1)
            ob.append([[int(x),int(s)] for x,s in zip(numer,norm)])
        tops=[]
        for st in [base,post]:
            # The integer sum is exact in binary64 when all partial sums fit.
            iy,ys,ymax=quantize(st["y"].double()*gain)
            assert width*qmax*ymax<=1<<53
            dot=iy@iq.T
            top=dot.topk(2)
            values=top.values.long().tolist()
            tops.append([[int(winner),*x,ys,ymax] for winner,x in zip(top.indices[:,0].tolist(),values)])
        for t,i in enumerate(ids):
            answers[i]=dict(index=queries[i][0],unit=queries[i][1],target=int(target[t]),
                z=[int(nominal[t]),int(delta[t]),int(actual[t])],amplitude=[float(base["amp"][t]),float(post["amp"][t])],
                input_products=list(map(int,projected[t])),output_row=list(map(int,b[t])),
                moments=[g[t] for g in ob],top=[g[t] for g in tops])
    return answers


def main(size,manifest,prefix="native_cert_"):
    t=time.monotonic()
    tok,body,head=initialize(size)
    data,labels=dataset(tok,body,head)
    # Use smaller chunks for the large vocabulary to limit GPU memory.
    mx=float(head.abs().max())
    shift=21-math.frexp(mx)[1]
    rounded=torch.empty_like(head,dtype=torch.double)
    for src,out in zip(head.split(8192),rounded.split(8192)):
        out.copy_(torch.round(src.double()*(2.**shift)))
    qmax=max(int(b.abs().max()) for b in rounded.split(8192))
    assert qmax<=1<<21
    eps=body.config.rms_norm_eps*Z**2
    assert eps.is_integer()
    emit("META",dict(mode=prefix+size,rev=MODELS[size][1],width=head.shape[1],grid=Z,
                     eps=int(eps)*head.shape[1],qmax=qmax,shift=shift,vocab=len(head)))
    for listseed,seed,rank,step,queries in manifest:
        if isinstance(listseed,list):
            rows=[p for s in listseed for p in prompts(tok,s)]
        else:
            rows=prompts(tok,listseed)
        pair,info=train(body,labels,data,seed,rank,.006 if rank==4 else .003,steps=(step,))
        key=f"{seed}/{rank}"
        proof=prove(body,head,(rounded,shift,qmax),rows,pair,queries)
        emit("FIT",dict(key=key,step=step,sha=digest(pair),listseed=listseed))
        pack(key,proof)
        print("PROOF",key,len(queries),round(time.monotonic()-t),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
