"""Verify rescaling, selection and merged-weight replays."""
import json
from pathlib import Path
from collections import Counter
from read_analysis import SEEDS, effect, strong, verify
from mech_records import save


def main():
    d=Path("results")
    obj,rep,ext=[json.loads((d/(k+".json")).read_bytes()) for k in
                 ("norm_replay","read_replication","mech_extension")]
    prior=rep["rows"]
    rows=obj["rows"]
    meta=obj["meta"]
    assert meta["revision"]==rep["meta"]["revision"] and meta["labels"]==rep["meta"]["labels"]
    old=prior["previous"]
    ps=prior["prompts"]+[ext["rows"]["prompts"][i] for i in old["ids"]]
    assert meta["targets"]==[p["target"] for p in ps]
    assert [fit["seed"] for fit in obj["fits"]]==[3881]+SEEDS
    assert [fit["sha256"] for fit in obj["fits"]]==[old["sha256"]]+[fit["sha256"] for fit in rep["fits"]]
    stats={}
    totals={size:Counter() for size in ("native","3","8.85")}
    worst=0
    for fit in obj["fits"]:
        seed=fit["seed"]
        for size,total in totals.items():
            key=f"{seed}/{size}"
            x=rows[key]
            assert abs(x["norm"]-(fit["norm"] if size=="native" else float(size)))<1e-5
            if size=="native":
                assert x["test"]==fit["test"]
            events,err=verify(ps,x["replay"],rows["base"],x["predictions"])
            worst=max(worst,err)
            hits=[e["index"] for e in events if e["index"]<576]
            values=Counter(n=576,eligible=0,correct=sum(a==b for a,b in zip(x["test"],meta["labels"],strict=True)),
                           reversed=len(hits),controls=len(events)-len(hits),large=0,
                           prose=sum(i%3==0 for i in hits),question=sum(i%3==1 for i in hits),
                           compact=sum(i%3==2 for i in hits))
            for i,(a,b) in enumerate(zip(rows["base"],x["predictions"],strict=True)):
                if i>=576: continue
                if a[0]==b[0]==ps[i]["target"]:
                    values["eligible"]+=1
                    values["large"]+=int(abs(effect(a)-effect(b))>=.1)
                    if strong(effect(a),effect(b)):
                        assert i in x["replay"]["ids"]
            stats[key]=dict(counts=dict(values),events=events)
            if seed!=3881:
                total.update(values)
            if seed==3881 or hits:
                print(key,dict(values),hits)
    assert totals["native"]["reversed"]==0 and stats["3881/native"]["counts"]["controls"]==4
    crossed={k:list(map(effect,v)) for k,v in rows["cross"].items()}
    print(totals,crossed,worst)
    save(d/"norm_summary.json",dict(by_fit=stats,fresh=totals,crossed=crossed,max_error=worst))


if __name__=="__main__":
    main()
