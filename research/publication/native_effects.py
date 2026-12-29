"""Summarize strict events, with list, read and seed reuse explicit."""
from collections import Counter
import json
from native_analysis import D,save,counts


def data(stem):
    return json.loads((D/("native_"+stem+".json")).read_bytes())


def summarize(size):
    table={}
    controls=data("control_"+size+"_summary")["by_fit"]
    final=data("final_"+size+"_evaluation")["fits"]
    for prefix in ("","again_","wide_"):
        run=prefix+size
        summary=data(run+"_summary")
        fits=final if prefix=="wide_" else controls
        ok={k for k,row in fits.items() if row["qualified"] and row["step"]!=32}
        events=[e for e in summary["events"] if e["key"] in ok]
        def moved(e,field):
            return e["base"]*e[field]<0 and abs(e[field])>=.05
        a=[e for e in events if e["ablated"]]
        positive_before=sum(e["base"]>0 for e in events)
        necessary=[e for e in a if (e["winner"]==e["ablated"][0])!=(e["winner"]==e["ablated"][1])]
        fields=dict(**counts(events),positive_before=positive_before,negative_before=len(events)-positive_before,
                    sign_flips=sum(e["changed_query"] for e in events),
                    read=sum(moved(e,"read") for e in events),rest=sum(moved(e,"rest") for e in events),
                    ablation_measured=len(a),winner_diff=sum(e["ablated"][0]!=e["ablated"][1] for e in a),
                    necessity_changes=len(necessary),by_seed=dict(Counter(e["key"] for e in events)),
                    cases=len({(e["key"],e["i"]) for e in events}))
        if necessary:fields["example"]=necessary[0]
        table[run]=fields
        print(run,{k:v for k,v in fields.items() if k not in ("by_seed","example")})
    units=sorted(set.intersection(*(set(x["by_unit"]) for x in table.values())))
    print("strict reads with events in all three",units)
    return dict(panels=table,common=units)


if __name__=="__main__":
    assert __debug__
    save(D/"native_effects.json",{size:summarize(size) for size in ("small","large")})
