"""Fresh training and fresh list draws for a paired test of query update size."""
import time
import torch
from read_replication import (init,task,capture,prompts,cache,evaluate,fit,adapter,check,emit,pack,REV)
from mech_query import all_scores


def main():
    start=time.monotonic()
    tok,body,head=init()
    sets,labelhead=task(tok,body,head,return_tokens=True)
    groups={k:capture(body,x) for k,x in sets.items()}
    rows=prompts(tok,834167)
    assert not {r["text"] for r in rows}.intersection(r["text"] for r in prompts(tok))
    blocks=cache(body,rows)
    base,_=evaluate(body,head,rows,blocks)
    test=groups["test"]
    seeds=list(range(7301,7325))
    emit("META",dict(mode="confirm_read",revision=REV,labels=test["target"].tolist(),seeds=seeds))
    pack("prompts",[{k:v for k,v in r.items() if k!="ids"} for r in rows])
    pack("base",base)
    for seed in seeds:
        (a,b),info=fit(body,labelhead,groups,seed)
        emit("FIT",info)
        for size in ("native","scaled"):
            key=str(seed)+"/"+size
            factors=a,b if size=="native" else b*(8.85/info["norm"])
            with adapter(body,factors):
                result,_=evaluate(body,head,rows,blocks)
                scores=all_scores(body,labelhead,test).argmax(1).tolist()
            ids={0,1,2}
            for i,(x,y) in enumerate(zip(base,result)):
                e,f=x[2]-x[3],y[2]-y[3]
                if x[0]==y[0]==rows[i]["target"] and e*f<0 and min(abs(e),abs(f))>=.049:
                    ids.add(i)
            rec=check(body,head,rows,factors,sorted(ids),("rest","read"))
            norm=float((factors[1].double()@a.double()).norm())
            pack(key,dict(norm=norm,predictions=result,test=scores,replay=rec))
            print("CHECK",key,len(ids),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
