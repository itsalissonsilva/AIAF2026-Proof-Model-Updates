"""Generate or verify a second, independently drawn sign panel."""
from pathlib import Path
import sys,json
from collections import Counter
from fractions import Fraction as F
import numpy as np
from mech_records import save
from pair_dual import cases,proposals,verify
from pair_summary import positive
from pair_decisions import screen
from recheck_pair import check,solve
from mech_analysis import paired,ci


def main(search):
    def load(k): return json.loads(Path("results/"+k+".json").read_bytes())
    data=load("pair_holdout")
    raw=load("pair_statistics")
    original=load("mech_main")
    assert all(raw["meta"][k]==data["meta"][k] for k in ("unit","rev","grid","eps"))
    prompts=data["rows"]["prompts"]
    assert len(prompts)==192 and len(set(p["text"] for p in prompts))==192
    for name in ("mech_main","mech_extension","read_replication","confirm_read"):
        assert not {p["text"] for p in load(name)["rows"]["prompts"]}.intersection(p["text"] for p in prompts)
    for i,p in enumerate(prompts):
        assert (i//2,i%2,i//2%3)==(p["draw"],p["swap"],p["style"])
        assert prompts[i^1]["target"]==p["rival"]
    labels=original["rows"]["task"]["labels"]
    z=data["meta"]["grid"]
    seeds=list(range(8021,8029))
    arms=["plain","paired","random"]
    fits={x["key"]:x for x in data["fits"]}
    assert len(fits)==len(data["fits"])==len({x["sha256"] for x in fits.values()})==24
    budgets=[]
    for seed in seeds:
        limits={fits[f"{seed}/{arm}"]["budget"] for arm in arms}
        assert len(limits)==1
        budgets+=list(limits)
    assert len(data["rows"]["readout"])==192
    for key,fit in fits.items():
        assert min(fit["grid"],key=lambda row:(abs(row[2]-128),row[3]))==fit["choice"]
        positive(fit["gram"])
        positive(fit["outgram"],False)
        assert sum(x*y for a,b in zip(fit["gram"],fit["outgram"]) for x,y in zip(a,b))<=z**4*F(fit["budget"],10**6)**2
    path=Path("results/holdout_proofs.json")
    answers={} if search else json.loads(path.read_bytes())
    counts=Counter()
    used=set()
    decisions={}
    for key,p in cases(data):
        r,s,y,t,yt,a,c,w,h,k,hk,b,o=p
        item=screen(r,s,yt,y,t,a,c,w,h,k,hk,b,o)
        item.update(id=key,original=p[-1])
        fitname,index=key.rsplit("/",1)
        if index=="0":
            fit=fits[fitname]
            rhs=np.array(data["rows"][fitname],dtype=object).reshape(-1,4).T
            inv=solve(fit["gram"],rhs)
            print(fitname,dict(counts),flush=True)
        i=int(index)
        H=rhs[:,2*i:2*i+2].T@inv[:,2*i:2*i+2]/(z*z)
        assert p[8:11]==(H[0,0],H[1,1],H[0,1])
        U=np.array([[w,a,c],[a,y,yt],[c,yt,t]],dtype=object)
        positive(U.tolist())
        if not item["accepted"] and not item["refuted"]:
            used.add(key)
            if search:
                ans=proposals(p)
                if not ans:
                    from pair_optimize import solve as sphere
                    ans=sphere(p)
                answers[key]=ans
            if not answers[key]:
                counts["open"]+=1
                decisions[key]="open"
                continue
            assert len(answers[key])==1 and verify(p,answers[key])
        mode=check(item,answers.get(key,{}),U,H,r-y,b)
        decisions[key]=mode
        counts[mode]+=1
    assert used==answers.keys() and len(decisions)==4608
    if search: save(path,answers)
    result=dict(budgets=budgets,totals=counts)
    metrics={}
    for arm in arms:
        keys=[f"{s}/{arm}" for s in seeds]
        v=np.array([[decisions[k+"/"+str(i)] for i in range(192)] for k in keys])
        lo=np.isin(v,["centered","quadratic"]).astype(int)
        hi=(v!="counterexample").astype(int)
        acc=(np.array([fits[k]["test"] for k in keys])==labels).astype(int)
        metrics[arm]=(lo,hi,acc)
        result[arm]=dict(accepted=int(lo.sum()),refuted=int((1-hi).sum()),accuracy=float(acc.mean()),
                         by_seed=lo.sum(1).tolist(),by_style=lo.reshape(8,32,3,2).sum((0,1,3)).tolist())
    lo,hi,acc=metrics["paired"]
    for arm in ("plain","random"):
        l,u,x=metrics[arm]
        result[arm].update(low_gain=paired(lo-u),high_gain=paired(hi-l),accuracy_gain=ci(acc-x))
    print(result)
    result["decisions"]=decisions
    save(Path("results/holdout_summary.json"),result)


if __name__=="__main__":
    assert __debug__
    main("--search" in sys.argv)
