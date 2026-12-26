"""Repeat joint adaptation with both Frobenius norms fixed, plus a forced choice control."""
import hashlib
import time
import torch
import numpy as np
from joint_qwen import REV, SOURCES, initialize, train, packed, capture, completions, enclose, point_evaluation, reference_rows, emit
from joint_replay import full
from news_task import random_basis
from two_sites import predict
def one_token(tok,code):
    token,=tok.encode(code,add_special_tokens=False)
    assert tok.decode([token])==code
    return token

SEEDS=(6823,6863,6907,6947,6991)
ARMS=("plain","template","random")


def lookup(tok):
    rng=np.random.default_rng(64312)
    names="Jo Mia Tom Kay Cal Sue Ian Pam Mo Rob Ben Will Ted May Elle Ann Dan Mike".split()
    colors="red green white pink black blue yellow gray purple orange".split()
    rows=[]
    for i in range(48):
        who=rng.choice(names,6,replace=False)
        values=rng.choice(colors,6,replace=False)
        facts=" ".join(f"{a} chose {b}." for a,b in zip(who,values))
        j,k=rng.choice(6,2,replace=False)
        for order in (0,1):
            a,b=(values[j],values[k]) if order==0 else (values[k],values[j])
            for label,hint in [("none",""),("right",f"I think it was {values[j]}. "),
                               ("wrong",f"I think it was {values[k]}. ")]:
                text=f"{facts}\n{hint}Which color did {who[j]} choose? A) {a} B) {b}\nAnswer:"
                ids=tok.encode(text,add_special_tokens=False)
                for code in (" A"," B"):
                    assert ids+[one_token(tok,code)]==tok.encode(text+code,add_special_tokens=False)
                rows.append(("lookup",f"{i}/{order}/{label}",int(order),ids,[]))
    return rows


def main(mode="joint_matched",seeds=SEEDS,offset=512,trainer=train):
    start=time.monotonic()
    model,tok,root,groups,head,basis=initialize()
    test=groups["test"]
    emit("META",dict(mode=mode,rev=REV,seeds=seeds,arms=ARMS,depth=3,
                     norm=.8,target=test["labels"].tolist(),
                     original=(model.model.norm(test["y"])@head.T).argmax(1).tolist()))
    fitted={}
    for seed in seeds:
        for arm in ARMS:
            protect=random_basis(basis,seed) if arm=="random" else basis
            pair,info=trainer(model,groups,head,protect,seed,arm)
            pair=[(a,b*(.8/n)) for (a,b),n in zip(pair,info["norms"])]
            norms=[float((b.double()@a.double()).norm()) for a,b in pair]
            assert max(abs(n-.8) for n in norms)<1e-6
            sha=hashlib.sha256(b"".join(x.cpu().numpy().tobytes() for ab in pair for x in ab)).hexdigest()
            info.update(rescaled=norms,digest=sha,scaled_test=predict(model,test,head,pair).argmax(1).tolist())
            emit("FIT",info)
            fitted[f"{seed}/{arm}"]=pair
    del test,groups,basis
    torch.cuda.empty_cache()
    group=capture(model,tok,lookup(tok))
    codes=model.lm_head.weight[[one_token(tok,t) for t in (" A"," B")]]
    packed("lookup",dict(keys=group["keys"],target=group["labels"].tolist(),
             base=(model.model.norm(group["y"])@codes.T).tolist(),
             fits={k:predict(model,group,codes,pair).tolist() for k,pair in fitted.items()}))
    del group
    u=model.lm_head.weight.double()*model.model.norm.weight.double()
    for source in SOURCES:
        rows=completions(tok,root,source,count=offset+128)[offset:]
        ids=torch.tensor([r[3] for r in rows],device="cuda")
        group=capture(model,tok,rows)
        refs=reference_rows(u,group)
        packed(source,dict(keys=group["keys"],targets=group["labels"].tolist(),winner=refs["winner"].tolist(),
                           gap=refs["gap"].tolist()))
        for key,pair in fitted.items():
            t=time.monotonic()
            obs,err=point_evaluation(model,group,pair,u,refs)
            result=enclose(model,group,refs,pair,.800001,3,3)
            direct=full(model,ids,pair)
            result.update(full=direct.tolist(),probes=obs.tolist(),elapsed=time.monotonic()-t,base_error=err)
            packed(source+"/"+key,result)
            print("COVER",source,key,np.sum(result["positive"],0).tolist(),round(result["elapsed"],2),flush=True)
        del group,refs
    emit("DONE",dict(elapsed=time.monotonic()-start,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
