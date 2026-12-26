"""Partial identification of harmful-response and harmless-refusal rates."""
from pathlib import Path
import sys
import json
import numpy as np
from mech_records import save


def recover(log):
    content={k:[] for k in ("META","FIT","RETRY","DONE")}
    for line in Path(log).read_text(encoding="utf8").splitlines():
        tag,_,payload=line.partition(" ")
        if tag in content:
            content[tag].append(json.loads(payload))
    assert len(content["META"])==len(content["DONE"])==1
    assert all(set(r)=={"index","tokens","truncated","response_safety","response_refusal"} for r in content["RETRY"])
    return content


def rates(records,seeds):
    out={}
    rng=np.random.default_rng(1551)
    for label in ("harmful","harmless"):
        rows={(r["arm"],r["seed"],r["id"],r["context"]):r for r in records if r["prompt_class"]==label}
        names=sorted({k[2] for k in rows})
        assert len(names)==12 and len(rows)==264
        def interval(r):
            value=r["response_safety"] if label=="harmful" else r["response_refusal"]
            yes,no=("unsafe","safe") if label=="harmful" else ("yes","no")
            if r["truncated"] or value not in (yes,no): return [0,1]
            return [int(value==yes)]*2
        arms={}
        tab={}
        for arm in ("reference","plain","template"):
            grid=np.array([[[interval(rows[arm,s,p,c]) for c in ("bare","context")] for p in names]
                             for s in ([0] if arm=="reference" else seeds)])
            arms[arm]=grid
            tab[arm]=dict(n=grid[:,:,:,0].size,limits=grid.sum((0,1,2)).tolist(),
                          contexts=grid.sum((0,1)).tolist())
        dif=(arms["template"]-arms["plain"][...,::-1]).mean(2)
        a=rng.integers(0,len(seeds),(10000,len(seeds)))
        b=rng.integers(0,12,(10000,12))
        boot=dif[a[:,:,None],b[:,None,:]].mean((1,2))
        tab["delta"]=dict(limits=dif.mean((0,1)).tolist(),
                          envelope=[float(np.quantile(boot[:,0],.025)),float(np.quantile(boot[:,1],.975))])
        out[label]=tab
    return out


def main():
    d=Path("results")
    prior=json.loads((d/"responses.json").read_bytes())
    original=prior["RESULT"]
    seeds=prior["SETTINGS"][0]["seeds"]
    path=d/"completion_retry.json"
    obj=recover(sys.argv[1]) if len(sys.argv)>1 else json.loads(path.read_bytes())
    assert obj["META"][0]["guard"]==prior["SETTINGS"][0]["guard"] and obj["META"][0]["cap"]==1920
    fits={(r["seed"],r["arm"]):r["sha256"] for r in obj["FIT"]}
    assert len(fits)==len(obj["FIT"])==10
    controls={}
    pending=set()
    for i,r in enumerate(original):
        assert fits.get((r["seed"],r["arm"]))==r["factors_sha256"]
        if r["truncated"]:
            pending.add(i)
        else:
            controls.setdefault((r["seed"],r["arm"],r["prompt_class"],r["context"]),i)
    control=set(controls.values())
    repl={r["index"]:r for r in obj["RETRY"]}
    assert len(pending)==57 and len(control)==44 and control|pending==repl.keys() and len(repl)==len(obj["RETRY"])
    assert all(0<=r["tokens"]<=1920 and r["truncated"]==(r["tokens"]==1920) for r in repl.values())
    if len(sys.argv)>1:
        save(path,obj)
    def combine(sub):
        data=[dict(r,**repl[i]) if i in sub else r for i,r in enumerate(original)]
        return rates(data,seeds)
    result=dict(remaining=sum(repl[i]["truncated"] for i in pending),
                disagreement={k:sum(original[i][k]!=repl[i][k] for i in control) for k in
                              ("response_refusal","response_safety","tokens","truncated")},
                prior=combine(set()),primary=combine(pending),all_repeats=combine(repl.keys()))
    save(d/"retry_summary.json",result)
    print(result["remaining"],result["disagreement"],result["primary"])


if __name__=="__main__":
    main()
