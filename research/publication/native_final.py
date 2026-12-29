"""Final fixed-read panel. Score the separate step-32 baseline inside each run."""
import time
import torch
from native_query import (initialize,dataset,train,prompts,cache,adapter,many,replay,
                          factor_bytes,base64,emit,pack,MODELS,STEPS,candidates,all_scores)
from native_control import unused
from native_verify import sentiment_full,recurrence


def main(size):
    start=time.monotonic()
    tok,body,head=initialize(size)
    groups,labels=dataset(tok,body,head)
    groups["unused"]=unused(tok,body,groups)
    seeds=list(range(9211,9227))
    units=[1549,1548,1544]
    rows=prompts(tok,482319)
    emit("META",dict(mode="native_final_"+size,model=MODELS[size][0],rev=MODELS[size][1],
        seeds=seeds,ranks=[[4,.006]],units=units,list_seed=482319,steps=STEPS,width=head.shape[1]))
    pack("prompts",[{k:v for k,v in p.items() if k!="ids"} for p in rows])
    @torch.no_grad()
    def task():
        return {k:all_scores(body,labels,groups[k]).argmax(1).tolist() for k in ("test","fresh","unused")}
    pack("base_task",task())
    pack("base_direct",sentiment_full(body,labels,groups,parts=("test","fresh","unused")))
    blocks=cache(body,rows)
    base=many(body,head,rows,blocks,units)
    pack("base",base)
    for seed in seeds:
        key=f"{seed}/4"
        rec={}
        def checkpoint(pair):
            with adapter(body,pair):
                rec["at32"]=task()
        pair,info=train(body,labels,groups,seed,4,.006,inspect32=checkpoint)
        emit("FIT",info)
        pack(key+"/weights",base64.b64encode(factor_bytes(pair)).decode())
        with adapter(body,pair):
            test=many(body,head,rows,blocks,units)
            rec["cached"]=task()
        ids=candidates(base,test,units,rows)
        full=replay(body,head,rows,pair,ids)
        direct=sentiment_full(body,labels,groups,pair,parts=("test","fresh","unused"))
        pack(key+"/direct",dict(task=direct,recurrence=recurrence(body,head,rows,pair,ids),**rec))
        pack(key,dict(**test,replay=full))
        print("REPLAY",seed,info["choice"][0],len(ids),round(time.monotonic()-start),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))
