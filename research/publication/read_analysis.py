"""Verify the replicated decisions and estimate crossed uncertainty over seeds and complete lists."""
from pathlib import Path
import json
import numpy as np
from mech_records import save
from mech_analysis import ci, summarize, validate_tasks

SEEDS=[6101,6131,6173,6203,6257,6301,6353,6397]


def effect(x):
    return x[2]-x[3]


def strong(a,b):
    return a*b<0 and min(abs(a),abs(b))>=.05


def verify(rows,rec,reference=None,updates=None):
    errors=[]
    subset=[]
    for j,i in enumerate(rec["ids"]):
        base=rec["base"][j]
        post=rec["post"][j]
        pairs=[(base,rec["cached"][j]),(post,rec["merged"][j])]
        if reference is not None:
            pairs += [(base,reference[i]),(post,updates[i])]
        for a,b in pairs:
            assert a[0]==b[0]
            errors.append(max(abs(u-v) for u,v in zip(a[1:],b[1:])))
        if base[0]==post[0]==rows[i]["target"] and strong(effect(base),effect(post)):
            terms={k:effect(rec[k][j]) for k in ("base","post","past","last","head","others")}
            subset.append(dict(index=i,text=rows[i]["text"],answer=rows[i]["answer"],other=rows[i]["other"],
                       effects=terms,gaps=[base[1],post[1]],query=[base[4],post[4]],
                       time_interaction=terms["post"]-terms["last"]-terms["past"]+terms["base"],
                       head_interaction=terms["last"]-terms["head"]-terms["others"]+terms["base"]))
    assert max(errors)<.002
    return subset,max(errors)


def main():
    d=Path("results")
    obj,prior,extension,original=(json.loads((d/(k+".json")).read_bytes()) for k in
                                 ("read_replication","mech_replay","mech_extension","mech_main"))
    r=obj["rows"]
    m=obj["meta"]
    assert m["revision"]==prior["meta"]["rev"] and m["channel"]==[22,12,13]
    assert [x["seed"] for x in obj["fits"]]==m["seeds"]==SEEDS
    assert m["labels"]==original["rows"]["task"]["labels"]
    _,accuracy=validate_tasks(obj["fits"],np.array(m["labels"]))
    assert r["previous"]["sha256"]==prior["meta"]["sha256"]
    old,error=verify(extension["rows"]["prompts"],r["previous"])
    assert [x["index"] for x in old]==prior["meta"]["indices"]
    ps=r["prompts"]
    assert len(ps)==576 and len(set(x["text"] for x in ps+extension["rows"]["prompts"]+original["rows"]["prompts"]))==1600
    for i,p in enumerate(ps):
        assert (p["draw"],p["swap"],p["style"])==(i//6,(i//3)%2,i%3)
        partner=ps[i+(-3 if p["swap"] else 3)]
        assert p["target"]==partner["rival"] and p["rival"]==partner["target"]
    target=np.array([p["target"] for p in ps])
    base=np.asarray(r["base"],dtype=float)
    assert base.shape==(576,5)
    after=[]
    cases=[]
    for seed in SEEDS:
        current=r[str(seed)]
        xs=current["predictions"]
        events,err=verify(ps,current["replay"],r["base"],xs)
        error=max(err,error)
        ix=current["replay"]["ids"]
        for i,(a,b) in enumerate(zip(r["base"],xs)):
            if a[0]==b[0]==target[i] and strong(effect(a),effect(b)):
                assert i in ix
        cases.extend([dict(seed=seed,style=ps[x["index"]]["style"],**x) for x in events])
        after.append(xs)
    pred=np.asarray(after,dtype=float)
    assert pred.shape==(8,576,5) and np.isfinite(pred).all() and np.isfinite(base).all()
    stable=pred[:,:,0]==base[:,0]
    ok=stable&(base[:,0]==target)
    shift=abs(pred[:,:,2]-pred[:,:,3]-(base[:,2]-base[:,3]))
    reverse=np.zeros_like(stable)
    for c in cases:
        reverse[SEEDS.index(c["seed"]),c["index"]]=True
    assert np.all(~reverse|ok)
    table={}
    for k,x in dict(stable=stable,stable_correct=ok,large_correct=ok&(shift>=.1),reversals=reverse,
                    changed_query=ok&(pred[:,:,4]*base[:,4]<0)).items():
        table[k]={**summarize(x),"by_format":x.reshape(8,96,2,3).sum((0,1,2)).tolist(),
                  "interval":ci(x.reshape(8,96,6).mean(2))}
    out=dict(base_correct=int((base[:,0]==target).sum()),by_format=(base[:,0]==target).reshape(-1,3).sum(0).tolist(),
             counts=table,accuracy=accuracy,old=old,cases=cases,largest_replay_error=error)
    print(out["base_correct"],out["by_format"],error,accuracy)
    print(table)
    for case in old+cases[:4]:
        print(case["index"],case["effects"])
    save(d/"read_summary.json",out)


if __name__=="__main__":
    main()
