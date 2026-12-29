"""Cross-run accounting. Keep absolute accuracy and matched comparisons separate."""
from pathlib import Path
import json
import numpy as np
from collections import Counter
from native_analysis import load,ci,counts,D,OLD
from mech_records import save


def summarize(size):
    results={}
    phases=[]
    summaries=[]
    for name in ("native_"+size,"native_again_"+size):
        phases.append(load(name))
        summaries.append(json.loads((D/(name+"_summary.json")).read_bytes()))
    assert [x["meta"]["seeds"] for x in phases]==[list(range(9011,9019)),list(range(9111,9119))]
    assert [x["meta"]["list_seed"] for x in phases]==[112901,326101]
    assert phases[0]["meta"]["units"]==phases[1]["meta"]["units"]
    assert phases[0]["rows"]["task"]==phases[1]["rows"]["task"]
    assert len({f["choice"][-1] for x in phases for f in x["fits"]})==32
    task=phases[0]["rows"]["task"]
    for rank in (4,16):
        stat={}
        for part in ("test","fresh"):
            y=np.array([x[1] for x in task[part]])
            baseline=[]
            model=[]
            ref=[]
            for p in phases:
                d=p["rows"]
                for seed in p["meta"]["seeds"]:
                    def acc(k):
                        if k=="base": pred=d.get("base_direct",d["base_task"])
                        else:
                            key=str(seed)+"/"+str(k)
                            pred=(d[key+"/direct"]["task"] if "base_direct" in d else
                                  next(x["accuracy"] for x in p["fits"] if x["seed"]==seed and x["rank"]==k))
                        return (np.array(pred[part])==y).astype(int)
                    baseline.append(acc("base"))
                    ref.append(acc(4))
                    model.append(acc(rank))
            x=np.stack(model)
            stat[part]=dict(correct=int(x.sum()),n=int(x.size),base=int(baseline[0].sum()),
                            vs_base=ci(x-np.stack(baseline)),vs_four=ci(x-np.stack(ref)))
        records=[f for summary in summaries for k,f in summary["by_fit"].items() if k.endswith("/"+str(rank))]
        stat["fits"]=dict(task=sum(f["passes"] for f in records),both=sum(f["passes"] and f["retrieval_ok"] for f in records))
        stat["retrieval"]=dict(correct=sum(f["scores"][2] for f in records),frozen=sum(s["frozen"][2]*8 for s in summaries),
                               n=16*576,eligible=sum(f["eligible"] for f in records))
        results[str(rank)]=stat
    for tier in ("all","task","both"):
        panels=[]
        for s in summaries:
            events=[]
            for e in s["events"]:
                row=s["by_fit"][e["key"]]
                if tier!="all" and not row["passes"]: continue
                if tier=="both" and not row["retrieval_ok"]: continue
                events.append(e)
            panels.append(events)
        def report(events):
            d=counts(events)
            d.update(distinct_cases=len(set((x["key"],x["i"]) for x in events)),
                     ranks=dict(Counter(str(x["rank"]) for x in events)),
                     styles=dict(Counter(str(x["i"]%3) for x in events)),
                     changed_query=sum(e["changed_query"] for e in events),
                     lost_if_ablated=sum(bool(e["ablated"]) and e["winner"]==e["ablated"][0]!=e["ablated"][1] for e in events),
                     ablation_changes=sum(bool(e["ablated"]) and e["ablated"][0]!=e["ablated"][1] for e in events))
            for kind in ["read","rest"]:
                d[kind]=sum(x[kind]*x["base"]<0 and abs(x[kind])>=.05 for x in events)
            return d
        a,b=panels
        shared=sorted({e["unit"] for e in a}&{e["unit"] for e in b})
        results[tier]=dict(initial=report(a),repeat=report(b),shared=shared,
                           repeated=sum(e["unit"] in shared for e in b))
        if b:
            e=max(b,key=lambda x:(x["unit"] in shared,min(abs(x["base"]),abs(x["post"]))))
            results[tier]["example"]=dict(**e,fit=summaries[1]["by_fit"][e["key"]])
    return results


if __name__=="__main__":
    assert __debug__
    results={size:summarize(size) for size in ("small","large")}
    for k,d in results.items():
        print(k,d["4"],d["16"])
        for tier in ("all","task","both"):
            print(tier,d[tier]["initial"]["total"],d[tier]["repeat"]["total"],d[tier]["shared"])
    save(D/"native_pooled.json",results)
