"""Rescale selected fits while keeping the direction of each query edit fixed."""
import time
import torch
from read_replication import (init, task, capture, prompts, extra, cache, evaluate, fit, SEEDS,
                              OLD, adapter, check, emit, pack, REV)
from mech_query import all_scores


def main():
    start=time.monotonic()
    tok,body,head=init()
    sets,labelhead=task(tok,body,head,return_tokens=True)
    groups={k:capture(body,x) for k,x in sets.items()}
    previous=extra(tok)
    rows=prompts(tok)+[previous[i] for i in OLD]
    blocks=cache(body,rows)
    base,_=evaluate(body,head,rows,blocks)
    test=groups["test"]
    emit("META",dict(mode="norm_replay",revision=REV,labels=test["target"].tolist(),
                     targets=[x["target"] for x in rows]))
    pack("base",base)
    last=rows[-4:]
    small=cache(body,last)
    _,saved=evaluate(body,head,last,small,save_raw=True)
    for seed in [3881]+SEEDS:
        (a,b),info=fit(body,labelhead,groups,seed)
        emit("FIT",info)
        for size in ("native",3,8.85):
            key=str(seed)+"/"+str(size)
            factors=a,b if size=="native" else b*(size/info["norm"])
            with adapter(body,factors):
                result,_=evaluate(body,head,rows,blocks)
                scores=all_scores(body,labelhead,test).argmax(1).tolist()
                if seed==3881 and size=="native":
                    pack("cross",{mode:evaluate(body,head,last,small,mode,saved)[0]
                                  for mode in ("rest","read","head")})
            ids={576,577,578,579}
            for i,(x,y) in enumerate(zip(base,result)):
                e,f=x[2]-x[3],y[2]-y[3]
                if x[0]==y[0]==rows[i]["target"] and e*f<0 and min(abs(e),abs(f))>=.049:
                    ids.add(i)
            rec=check(body,head,rows,factors,sorted(ids))
            norm=float((factors[1].double()@a.double()).norm())
            pack(key,dict(norm=norm,predictions=result,test=scores,replay=rec))
            print("CHECK",key,len(ids),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
