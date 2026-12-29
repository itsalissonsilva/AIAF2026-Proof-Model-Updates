"""Keep the final 2B fits and score four additional panels on head 12 coordinate 8."""
import time,base64
from native_query import (initialize,dataset,train,cache,prompts,emit,pack,many,replay,adapter,
                          factor_bytes,MODELS,STEPS)
from native_verify import recurrence
import torch


def main():
    start=time.monotonic()
    tok,body,head=initialize("large")
    groups,labels=dataset(tok,body,head)
    seeds=list(range(9211,9227))
    lists=list(range(581121,581125))
    unit=1544
    sample=[]
    for s in lists:
        for item in prompts(tok,s):
            item["draw"]=len(sample)//6
            sample.append(item)
    emit("META",dict(mode="native_opportunity_large",model=MODELS["large"][0],rev=MODELS["large"][1],
                     seeds=seeds,ranks=[[4,.006]],units=[unit],list_seeds=lists,steps=STEPS,width=head.shape[1]))
    pack("prompts",[{k:v for k,v in p.items() if k!="ids"} for p in sample])
    blocks=cache(body,sample)
    base=many(body,head,sample,blocks,[unit])
    pack("base",base)
    indexes=[i for i,a in enumerate(base["values"]) if a[0]==sample[i]["target"] and abs(a[2]-a[3])>=.05]
    pack("indexes",indexes)
    print("FROZEN",len(indexes),round(time.monotonic()-start),flush=True)
    for seed in seeds:
        key=f"{seed}/4"
        pair,info=train(body,labels,groups,seed,4,.006)
        emit("FIT",info)
        with adapter(body,pair):
            current=many(body,head,sample,blocks,[unit])
        # Replay every potential opportunity, regardless of the adapted answer or effect.
        ids=[(i,unit) for i,a in enumerate(base["values"])
             if i<3 or (a[0]==sample[i]["target"] and abs(a[2]-a[3])>=.048)]
        full=replay(body,head,sample,pair,ids)
        cross=recurrence(body,head,sample,pair,ids)
        pack(key,dict(**current,replay=full,recurrence=cross))
        print("REPLAY",seed,info["choice"][0],len(ids),round(time.monotonic()-start),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
