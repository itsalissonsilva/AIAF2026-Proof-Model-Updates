"""Paired inference for a held-out intervention on update size."""
import json
from pathlib import Path
import numpy as np
from read_analysis import effect,strong,verify
from mech_records import save


def interval(grid,seed=81771):
    a,b=grid.shape
    rng=np.random.default_rng(seed)
    x=rng.multinomial(a,np.ones(a)/a,10000)
    y=rng.multinomial(b,np.ones(b)/b,10000)
    draws=((x@grid)*y).sum(1)/(a*b)
    return [float(grid.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def main():
    root=Path("results")
    obj,prior,first,second=(json.loads((root/(k+".json")).read_bytes()) for k in
                             ("confirm_read","read_replication","mech_main","mech_extension"))
    meta=obj["meta"]
    assert meta["revision"]==prior["meta"]["revision"] and meta["labels"]==prior["meta"]["labels"]
    rows=obj["rows"]
    ps=rows["prompts"]
    assert len(ps)==576
    assert len({p["text"] for x in [obj,prior,first,second] for p in x["rows"]["prompts"]})==2176
    for i,p in enumerate(ps):
        assert (p["draw"],p["swap"],p["style"])==(i//6,(i//3)%2,i%3)
        assert ps[i+(-3 if p["swap"] else 3)]["rival"]==p["target"]
    seeds=list(range(7301,7325))
    assert [x["seed"] for x in obj["fits"]]==meta["seeds"]==seeds
    assert len({x["sha256"] for x in obj["fits"]})==24
    stats={}
    vec={}
    accuracy={}
    eligible={}
    worst=0.
    for arm in ["native","scaled"]:
        v=np.zeros((24,576),int)
        acc=np.zeros((24,192),int)
        correct=np.zeros_like(v)
        cases=[]
        for j,f in enumerate(obj["fits"]):
            rec=rows[str(f["seed"])+"/"+arm]
            assert abs(rec["norm"]-(f["norm"] if arm=="native" else 8.85))<1e-5
            assert f["choice"]==min(f["grid"],key=lambda r:(abs(r[2]-128),r[3]))
            if arm=="native": assert rec["test"]==f["test"]
            acc[j]=np.array(rec["test"])==meta["labels"]
            rx=rec["replay"]
            sub,error=verify(ps,rx,rows["base"],rec["predictions"])
            worst=max(worst,error)
            for i,(a,b) in enumerate(zip(rows["base"],rec["predictions"],strict=True)):
                if a[0]==b[0]==ps[i]["target"]:
                    correct[j,i]=1
                    if strong(effect(a),effect(b)): assert i in rx["ids"]
            for e in sub:
                i=e["index"]
                assert correct[j,i]==1
                v[j,i]=1
                loc=rx["ids"].index(i)
                e["effects"].update({m:effect(rx[m][loc]) for m in ("rest","read")})
                cases.append(dict(seed=f["seed"],**e))
        vec[arm]=v.reshape(24,96,6).mean(2)
        eligible[arm]=correct.reshape(24,96,6).mean(2)
        accuracy[arm]=acc
        swaps={}
        for m in ["rest","read","head","others","past","last"]:
            effects=[e["effects"] for e in cases]
            swaps[m]=dict(same_as_post=sum(x[m]*x["post"]>0 for x in effects),
                          threshold=sum(strong(x[m],x["base"]) for x in effects))
        stats[arm]=dict(events=len(cases),eligible=int(correct.sum()),accuracy=int(acc.sum()),
                        by_seed=v.sum(1).tolist(),by_style=v.reshape(-1,3).sum(0).tolist(),
                        prompts=len({e["index"] for e in cases}),lists=len({e["index"]//6 for e in cases}),
                        seeds=int((v.sum(1)>0).sum()),substitutions=swaps,rate=interval(vec[arm]))
        print(arm,stats[arm])
        stats[arm]["cases"]=cases
    for name,data in [("rate",vec),("accuracy",accuracy),("eligibility",eligible)]:
        stats[name+"_change"]=interval(data["scaled"]-data["native"])
        print(name,stats[name+"_change"])
    stats["worst"]=worst
    save(root/"confirm_summary.json",stats)


if __name__=="__main__":
    main()
