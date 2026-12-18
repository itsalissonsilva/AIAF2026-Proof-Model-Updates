"""Validate held-out adapter digests, repeated forward passes and paired counts."""
import numpy as np
from mech_analysis import ROOT, SEEDS, load, measures, paired, save, summarize


def main():
    extra = load("mech_extension")
    query = load("mech_query")
    test = load("mech_main")["rows"]["prompts"]
    assert extra["meta"]["rev"]==query["meta"]["rev"]
    assert extra["meta"]["unit"]==query["meta"]["unit"]
    assert extra["fits"]==[{k:r[k] for k in ("seed","choice","sha256")} for r in query["fits"]]
    base = extra["rows"]["base"]
    rows = extra["rows"]["prompts"]
    assert len(rows)==768 and len(set(r["text"] for r in rows+test))==1024
    for p,q in zip(rows[::2],rows[1::2]):
        assert p["pair"]==q["pair"] and (p["target"],p["rival"])==(q["rival"],q["target"])
    rec = [extra["rows"][str(s)] for s in SEEDS]
    targets = np.array([p["target"] for p in rows])
    flags,new = measures(base,np.array(base["ablated"]),rec,targets)
    flags["query_change_correct"] = (np.array([r["amplitude"] for r in rec])*base["amplitude"]<0)&flags["stable_correct"]
    errors = []
    cases = []
    for k,row in enumerate(rec):
        ix = row["indices"]
        assert len(ix)==3
        for anchor,sample in [(base,row["reference"]),(row,row["folded"])]:
            for key in ("winner","removed_winner"):
                assert np.array_equal(np.array(anchor[key])[ix],sample[key])
            for key in ("margin","ablated","amplitude"):
                errors.append(float(np.max(abs(np.array(anchor[key])[ix]-sample[key]))))
        for j,i in enumerate(ix):
            assert flags["stable_correct"][k,i]
            ref = row["reference"]
            folded = row["folded"]
            vals = [r["margin"][j]-r["ablated"][j] for r in (ref,folded)]
            rev = vals[0]*vals[1]<0 and min(map(abs,vals))>=.05
            assert flags["reversed_correct"][k,i]==rev
            cases.append(dict(seed=SEEDS[k],index=i,**rows[i],effects=vals,reversal=rev,
                       query=[r["amplitude"][j] for r in (ref,folded)],
                       gaps=[r["gap"][j] for r in (ref,folded)]))
    assert max(errors)<.001
    cases.sort(key=lambda v:(v["reversal"],min(map(abs,v["effects"])) if v["reversal"]
                             else abs(v["effects"][0]-v["effects"][1])),reverse=True)
    summary = dict(correct=int(np.sum(targets==base["winner"])),unique=len(set(base["winner"])),
                   errors=base["errors"],replay_error=max(errors),examples=cases,
                   counts={k:summarize(x) for k,x in flags.items()},
                   fractions={k:paired(flags[k]) for k in ("stable_correct","reversed_correct","large_correct")})
    summary["domains"] = {domain:{k:int(np.sum(flags[k][:,i*192:(i+1)*192]))
         for k in ("stable_correct","large_correct","reversed_correct")}
         for i,domain in enumerate(("letter","color","animal","number"))}
    save(ROOT/"mech_extension_summary.json",summary)
    print(summary["correct"],summary["unique"],max(errors),summary["domains"],cases[0])
    print({k:(x["count"],x["by_seed"]) for k,x in summary["counts"].items()})


if __name__=="__main__":
    main()
