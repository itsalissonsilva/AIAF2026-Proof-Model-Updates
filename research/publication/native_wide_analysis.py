"""Check all original reads on the very same final fits, separately from the primary test."""
import json,sys
import numpy as np
from collections import Counter
from native_analysis import D,analyze,collect,counts,load,save


def results(name,suffix="summary"):
    return json.loads((D/(name+"_"+suffix+".json")).read_bytes())


def opportunity(run,unit):
    items=run["rows"]["prompts"]
    x=np.asarray(run["rows"]["base"]["values"])
    j=run["meta"]["units"].index(unit)
    effect=x[:,2]-x[:,j+3]
    ok=x[:,0]==[r["target"] for r in items]
    def summary(good):
        ids=np.flatnonzero(good&ok)
        return [len(ids),len(set(int(i)//6 for i in ids))]
    return dict(unit=unit,frozen_correct=int(ok.sum()),strong=summary(abs(effect)>=.05),
                screen=summary(abs(effect)>=.048),max_abs=float(abs(effect[ok]).max()))


def diagnostics(size):
    out={}
    for label in ("native_","native_again_","native_final_"):
        run=load(label+size)
        primary={"small":1548,"large":1544}[size]
        out[label+size]=opportunity(run,primary)
    return out


def main(size):
    w="native_wide_"+size
    f="native_final_"+size
    first=load("native_"+size)
    old=load(f)
    run=load(w)
    sr,fr=results(w),results(f)
    control=results(f,"evaluation")
    assert run["meta"]["units"]==first["meta"]["units"]
    for k in ("seeds","model","rev","steps","ranks","list_seed","width"):
        assert run["meta"][k]==old["meta"][k]
    assert run["fits"]==old["fits"]
    x,y=run["rows"],old["rows"]
    assert all(x[k]==y[k] for k in ("prompts","task"))
    assert set(x["base_task"])=={"test","fresh"}
    assert set(y["base_task"])=={"test","fresh","unused"}
    for part in x["base_task"]:
        for mode in ("base_task","base_direct"):
            assert x[mode][part]==y[mode][part]
    assert sr["audited"] and sr["frozen"]==fr["frozen"]
    assert not any(sr["label_disagreements"].values())
    for key,a in sr["by_fit"].items():
        assert x[key+"/weights"]==y[key+"/weights"]
        for k in ("step","norm","scores","eligible","passes","retrieval_ok"):
            assert a[k]==fr["by_fit"][key][k]
        for part in ("test","fresh"):
            assert x[key+"/direct"]["task"][part]==y[key+"/direct"]["task"][part]
        assert [r[0] for r in x[key]["values"]]==[r[0] for r in y[key]["values"]]
    overlap=set(run["meta"]["units"])&set(old["meta"]["units"])
    def cases(summary):
        return {(e["key"],e["i"],e["unit"]) for e in summary["events"] if e["unit"] in overlap}
    assert cases(sr)==cases(fr)
    good={k for k,v in control["fits"].items() if v["qualified"]}
    out=dict(primary=diagnostics(size),overlap=sorted(overlap),
             opportunity=[opportunity(run,u) for u in run["meta"]["units"]])
    for group in ("all","strict"):
        keys=set(sr["by_fit"]) if group=="all" else good
        ev=[e for e in sr["events"] if e["key"] in keys]
        def flip(e,k):return e["base"]*e[k]<0 and abs(e[k])>=.05
        prior=[{e["unit"] for e in results(pre+size)["events"]} for pre in ("native_","native_again_")]
        stat=dict(**counts(ev),accepted=len(keys),denominator=576*len(keys),
             eligible=sum(sr["by_fit"][k]["eligible"] for k in keys),
             pairs=len({(e["key"],e["i"]) for e in ev}),
             sign=sum(e["changed_query"] for e in ev),
             read=sum(flip(e,"read") for e in ev),rest=sum(flip(e,"rest") for e in ev),
             ablated=sum(e["ablated"][0]!=e["ablated"][1] for e in ev),
             by_fit=dict(Counter(e["key"] for e in ev)),
             common=sorted(set.intersection({e["unit"] for e in ev},*prior)))
        if ev:
            stat["example"]=max(ev,key=lambda e:min(abs(e["base"]),abs(e["post"])))
        out[group]=stat
        print(size,group,{k:v for k,v in stat.items() if k not in ("by_fit","example")})
    print(out["primary"])
    save(D/(w+"_evaluation.json"),out)


if __name__=="__main__":
    assert __debug__
    for arg in sys.argv[1:]:
        name=collect(arg) if arg.endswith(".log") else arg
        analyze(name)
        main(name.split("_")[-1])
