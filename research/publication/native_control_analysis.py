"""Compare immutable selected factors to the same optimizer at step 32."""
from collections import Counter
import sys,json
import numpy as np
from native_analysis import D,load,ci,collect,counts,save
from native_single import choose


def main(size):
    ctrl=load("native_control_"+size)
    refs=ctrl["rows"]
    paths=["native_"+size,"native_again_"+size]
    item={k:load(k) for k in paths}
    summaries={k:json.loads((D/(k+"_summary.json")).read_bytes()) for k in paths}
    unit=choose(summaries[paths[0]])
    sets=("test","fresh","unused")
    unused=refs["unused"]
    identities={p[0] for group in refs["task"].values() for p in group}
    assert not identities.intersection(k for k,y in unused) and len(set(k for k,y in unused))==len(unused)
    assert 64<=len(unused)<=128 and sum(y for k,y in unused)*2==len(unused)
    truth={s:np.array([x[1] for x in (unused if s=="unused" else refs["task"][s])]) for s in sets}
    def compare(a):
        return {s:(truth[s]==a[s]).astype(int) for s in sets}
    def totals(x):return [int(x[k].sum()) for k in sets]
    base=compare(refs["frozen"])
    records={}
    eligible={}
    trials={}
    for name,data in item.items():
        summary=summaries[name]
        assert data["meta"]["rev"]==ctrl["meta"]["revision"]
        assert data["rows"]["task"]==refs["task"]
        assert all(refs["frozen"][s]==data["rows"]["base_task"][s] for s in sets[:2])
        for f in data["fits"]:
            key=str(f["seed"])+"/"+str(f["rank"])
            rec=refs[key]
            assert rec["at32"]==next(r[3] for r in f["grid"] if r[0]==32)
            assert rec["choice"]==f["choice"]
            assert all(rec["selected"][s]==f["accuracy"][s] for s in sets[:2])
            a,b=compare(rec["selected"]),compare(rec["reference"])
            trials[key]=a,b
            selected,reference=totals(a),totals(b)
            first=summary["by_fit"][key]
            assert first["scores"][:2]==selected[:2]
            if f["choice"][0]==32:
                assert rec["reference"]==rec["selected"]
            no_loss=all(x>=max(r,z) for x,r,z in zip(selected,reference,totals(base)))
            qualified=first["passes"] and first["retrieval_ok"] and no_loss
            records[key]=dict(selected=selected,reference=reference,no_loss=no_loss,qualified=qualified,
                              retrieval=first["scores"][-1],step=first["step"],events=first["events"])
        events=summary["events"]
        result={}
        for group in ("all","distinct","single","original","rank16"):
            ok={k for k,x in records.items() if x["qualified"] and k in summary["by_fit"]
                and (group!="distinct" or x["step"]!=32) and (group!="rank16" or k.endswith("/16"))}
            sub=[e for e in events if e["key"] in ok and (group!="single" or e["unit"]==unit)
                 and (group!="original" or e["unit"]==1549)]
            stat=counts(sub)
            stat.update(n_fits=len(ok),cases=len({(x["key"],x["i"]) for x in sub}),
                        denominator=576*len(ok),eligible=sum(summary["by_fit"][k]["eligible"] for k in ok),
                        keys=sorted(ok),decisive=sum(bool(x["ablated"]) and x["ablated"][0]!=x["ablated"][1] for x in sub))
            if sub:
                e=max(sub,key=lambda z:(min(abs(z["base"]),abs(z["post"])),min(z["gap"])))
                stat.update(example=e)
            result[group]=stat
        eligible[name]=result
    assert len(records)==32
    table={}
    for rank in (4,16):
        group=[x for k,x in trials.items() if k.endswith("/"+str(rank))]
        vals={}
        for s in sets:
            x=np.stack([v[s] for v,w in group])
            y=np.stack([w[s] for v,w in group])
            vals[s]=dict(n=int(x.size),selected=int(x.sum()),reference=int(y.sum()),vs32=ci(x-y),
                         vs_base=ci(x-base[s]))
        table[rank]=vals
    out=dict(frozen=totals(base),unit=unit,by_fit=records,qualified=eligible,ranks=table)
    print(size,totals(base),len(unused))
    for k,v in eligible.items():
        print(k,[(g,y["n_fits"],y["total"],y["seeds"],y["prompts"]) for g,y in v.items()])
    print(table)
    save(D/("native_control_"+size+"_summary.json"),out)


if __name__=="__main__":
    assert __debug__
    for v in sys.argv[1:]:
        name=collect(v) if v.endswith(".log") else v
        main(name.split("_")[-1])
