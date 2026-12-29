"""Select one read per model from the first run, then count disjoint repetitions."""
from collections import Counter
import json
from native_analysis import D,OLD,counts,save


def choose(summary):
    events=[x for x in summary["events"] if summary["by_fit"][x["key"]]["passes"]]
    def score(u):
        a=[e for e in events if e["unit"]==u]
        return -len({x["seed"] for x in a}),-len({x["i"] for x in a}),u
    return min({e["unit"] for e in events},key=score,default=OLD)


def classify(summary,unit):
    rows=summary["by_fit"]
    ans={}
    for group in ["all","task","both","rank16","both16"]:
        def keep(key):
            fit=rows[key]
            if group=="all": return True
            if group in ("rank16","both16") and not key.endswith("/16"): return False
            return fit["passes"] and (not group.startswith("both") or fit["retrieval_ok"])
        fits=[k for k in rows if keep(k)]
        events=[e for e in summary["events"] if e["key"] in fits and (unit is None or e["unit"]==unit)]
        coords=Counter(x["unit"] for x in events)
        assert len({(e["key"],e["i"],e["unit"]) for e in events})==len(events)
        out=counts(events)
        out.pop("by_unit")
        out.update(n_fit=len(fits),eligible=sum(rows[k]["eligible"] for k in fits),
                   n=576*len(fits),cases=len({(x["key"],x["i"]) for x in events}),
                   sign_q=sum(e["changed_query"] for e in events),
                   sign_read=sum(e["base"]*e["read"]<0 and abs(e["read"])>=.05 for e in events),
                   sign_rest=sum(e["base"]*e["rest"]<0 and abs(e["rest"])>=.05 for e in events),
                   ablated_change=sum(bool(e["ablated"]) and e["ablated"][0]!=e["ablated"][1] for e in events))
        if events:
            e=max(events,key=lambda e:(min(abs(e["base"]),abs(e["post"])),min(e["gap"])))
            out["example"]=dict(**e,fit=rows[e["key"]])
        ans[group]=out
    return ans


def main():
    out={}
    for size in ("small","large"):
        study={}
        for name in ("native_"+size,"native_again_"+size):
            summary=json.loads((D/(name+"_summary.json")).read_bytes())
            if not study:
                unit=choose(summary)
                study.update(unit=unit,head=unit//128,coordinate=unit%128)
            study[name]={lab:classify(summary,v) for lab,v in (("single",unit),("original",OLD),("panel",None))}
            print(name,unit)
            for k,v in study[name].items():
                print(k,[(x,y["total"],y["n_fit"],y["seeds"],y["prompts"]) for x,y in v.items()])
        out[size]=study
    save(D/"native_single.json",out)


if __name__=="__main__":
    main()
