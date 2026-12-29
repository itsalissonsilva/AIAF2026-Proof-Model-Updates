"""Score native checkpoint selection against the standard, unscaled step 32."""
import io
import time
import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from native_query import initialize,dataset,adapter,digest,train,all_scores,pack,emit,SST_REV,MODELS,capture


def unused(tok,body,groups):
    used={tuple(t[:n+1]) for g in groups.values() for t,n in zip(g["ids"].tolist(),g["last"].tolist())}
    assert len(used)==800
    resp=requests.get(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REV}/default/sst2-validation.parquet",timeout=90)
    resp.raise_for_status()
    table=pq.read_table(io.BytesIO(resp.content)).to_pydict()
    pool=[[],[]]
    for idx in np.random.default_rng(202021).permutation(len(table["label"])):
        text=" ".join(table["sentence"][idx].split())
        ids=tok.encode("Classify the sentiment of this movie review. Answer using the label code A or B.\nReview: "+text+"\nLabel:",add_special_tokens=False)
        if len(ids)>112 or tuple(ids) in used: continue
        used.add(tuple(ids))
        label=table["label"][idx]
        pool[label].append((ids,label,f"validation/{idx}"))
    n=min(64,len(pool[0]),len(pool[1]))
    assert n>=32
    rows=pool[0][:n]+pool[1][:n]
    pack("unused",[[x[2],x[1]] for x in rows])
    return capture(body,rows)


def main(size):
    t=time.monotonic()
    tok,body,head=initialize(size)
    groups,labels=dataset(tok,body,head)
    groups["unused"]=unused(tok,body,groups)
    emit("META",dict(mode="native_control_"+size,revision=MODELS[size][1]))
    @torch.no_grad()
    def scores():
        return {k:all_scores(body,labels,groups[k]).argmax(1).tolist() for k in ("test","fresh","unused")}
    pack("frozen",scores())
    for seed in [*range(9011,9019),*range(9111,9119)]:
        for rank,lr in [(4,.006),(16,.003)]:
            rec={}
            def check(factors):
                rec["at32"]=digest(factors)
                with adapter(body,factors):
                    rec["reference"]=scores()
            fitted,info=train(body,labels,groups,seed,rank,lr,inspect32=check)
            rec["choice"]=info["choice"]
            with adapter(body,fitted):
                rec["selected"]=scores()
            pack(f"{seed}/{rank}",rec)
            print("CHECK",seed,rank,round(time.monotonic()-t),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
