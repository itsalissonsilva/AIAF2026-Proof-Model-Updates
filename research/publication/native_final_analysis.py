"""Assess the fixed reads without selecting more units from the final panel."""
from collections import Counter
import json,sys
import numpy as np
from native_analysis import D,load,ci,analyze,collect,save
from native_single import choose


def main(size):
    name="native_final_"+size
    src=load(name)
    r=src["rows"]
    summary=json.loads((D/(name+"_summary.json")).read_bytes())
    primary=choose(json.loads((D/("native_"+size+"_summary.json")).read_bytes()))
    assert primary=={"small":1548,"large":1544}[size]
    control=load("native_control_"+size)["rows"]
    assert r["task"]==control["task"] and r["unused"]==control["unused"]
    labels={k:np.array([x[1] for x in r["task"][k]]) for k in ["test","fresh"]}
    labels["unused"]=np.array([x[1] for x in r["unused"]])
    keys=[str(s)+"/4" for s in range(9211,9227)]
    assert list(summary["by_fit"])==keys
    assert summary["audited"] and len(keys)==16
    scores={}
    for k in labels:
        assert r["base_direct"][k]==control["frozen"][k]
        scores[k]={}
        for mode in ["task","at32","cached"]:
            scores[k][mode]=np.array([r[key+"/direct"][mode][k] for key in keys])
        assert np.array_equal(scores[k]["task"],scores[k]["cached"])
    assert not any(summary["label_disagreements"].values())
    stats={}
    for k,y in labels.items():
        chosen=(scores[k]["task"]==y).astype(int)
        ref=(scores[k]["at32"]==y).astype(int)
        base=(np.asarray(r["base_direct"][k])==y).astype(int)
        stats[k]=dict(n=int(chosen.size),selected=int(chosen.sum()),reference=int(ref.sum()),
                      frozen=int(base.sum()),vs32=ci(chosen-ref),vs_base=ci(chosen-base))
    fits={}
    for i,key in enumerate(keys):
        row=summary["by_fit"][key]
        selected=[int((scores[k]["task"][i]==y).sum()) for k,y in labels.items()]
        reference=[int((scores[k]["at32"][i]==y).sum()) for k,y in labels.items()]
        assert selected[:2]==row["scores"][:2]
        if row["step"]==32: assert selected==reference
        no_loss=all(x>=max(y,stats[k]["frozen"]) for x,y,k in zip(selected,reference,labels))
        ok=no_loss and row["retrieval_ok"] and row["passes"] and row["step"]!=32
        fits[key]=dict(selected=selected,reference=reference,step=row["step"],retrieval=row["scores"][2],
                       qualified=ok,eligible=row["eligible"],no_loss=no_loss)
    outcomes={}
    for unit in src["meta"]["units"]:
        results={}
        for group in ("all","task","both","strict"):
            def admit(k):
                row=summary["by_fit"][k]
                if group=="all":return True
                if group=="task":return row["passes"]
                if group=="both":return row["passes"] and row["retrieval_ok"]
                return fits[k]["qualified"]
            qualifying=[k for k in keys if admit(k)]
            ev=[e for e in summary["events"] if e["unit"]==unit and e["key"] in qualifying]
            z=np.zeros((16,576),int)
            for e in ev:z[keys.index(e["key"]),e["i"]]=1
            results[group]=dict(n_fit=len(qualifying),events=len(ev),fits=len({e["key"] for e in ev}),
                        prompts=len({e["i"] for e in ev}),lists=len({e["i"]//6 for e in ev}),
                        by_seed=z.sum(1).tolist(),n=len(qualifying)*576,
                        eligible=sum(fits[k]["eligible"] for k in qualifying),
                        sign_flip=sum(e["changed_query"] for e in ev),
                        read=sum(e["read"]*e["base"]<0 and abs(e["read"])>=.05 for e in ev),
                        rest=sum(e["rest"]*e["base"]<0 and abs(e["rest"])>=.05 for e in ev),
                        ablated=sum(e["ablated"][0]!=e["ablated"][1] for e in ev))
            if group=="all":results[group]["rate"]=ci(z.reshape(16,96,6).mean(2))
            if ev:results[group]["example"]=max(ev,key=lambda e:min(abs(e["base"]),abs(e["post"])))
        outcomes[unit]=results
    print(size,"primary",primary,"frozen",summary["frozen"],stats)
    for unit,row in outcomes.items():
        print(unit,[(k,x["n_fit"],x["events"],x["fits"],x["prompts"]) for k,x in row.items()])
    print([(k,v) for k,v in fits.items() if v["qualified"]])
    save(D/(name+"_evaluation.json"),dict(fits=fits,stats=stats,primary=primary,outcomes=outcomes))


if __name__=="__main__":
    assert __debug__
    for arg in sys.argv[1:]:
        name=collect(arg) if arg.endswith(".log") else arg
        analyze(name)
        main(name.split("_")[-1])
