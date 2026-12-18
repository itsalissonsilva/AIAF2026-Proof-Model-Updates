"""Audit two-site Qwen records, export scale covers and reproduce paired estimates."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from joint_records import compact
from summarize_followup import paired_interval, save

SEEDS = [1613,1721,1877,1999,2081]
SOURCES = ["wiki","lambada"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(x):
    return dict(total=int(x.size),count=int(x.sum()),fraction=float(x.mean()),
                counts_by_seed=x.sum(1).tolist())


def contrast(x,y):
    return paired_interval(x.astype(float)-y)


def panel_stats(base):
    counts = Counter(base["winner"])
    n = len(base["winner"])
    h = -sum((k/n)*math.log(k/n) for k in counts.values())
    return dict(n=n, distinct=len(counts), top5=counts.most_common(5), effective=math.exp(h),
                distinct_targets=len(set(base["targets"])),
                correct=int(np.sum(np.array(base["winner"])==base["targets"])),
                clearance_quantiles=np.quantile(base["clearance"],[0,.25,.50,.75,1]).tolist())


def check_cover(row,idx,witnesses,key):
    data = row["3"]
    flags = data["positive"][idx]
    assert not flags[1] or flags[0]
    for j,family in enumerate(["rectangle","row"]):
        pieces = []
        pos = 0
        for level,node,*floor in data["leaves"][idx]:
            assert 0<=level<=3 and 0<=node<2**level and min(floor)>=0
            if floor[j]:
                step = 8>>level
                assert pos==node*step
                pos += step
                pieces.append(dict(lo=pos-step,hi=pos,floor=floor[j]))
        assert bool(pieces)==flags[j]
        if pieces:
            assert pos==8 and len(pieces)==data["counts"][idx][j]
            assert min(p["floor"] for p in pieces)==math.floor(data["minimum"][idx][j]*(1<<30))
            witnesses.append(dict(id=f"{key}/{idx}/{family}",pieces=pieces))


def metrics(rows,base,witnesses):
    winner = np.array(base["winner"])
    target = np.array(base["targets"])
    n = len(winner)
    full = [r["full_check"] for r in rows]
    assert all(r["n"]==8 and r["winner_mismatches"]==0 for r in full)
    probes = np.array([r["probes"] for r in rows])
    assert probes.shape==(len(rows),n,6)
    keep = probes==winner[None,:,None]
    end = probes[:,:,5]
    actual = end==winner
    outcomes = end==target
    correct = winner==target
    x = dict(retained=actual, observed=keep.all(2), accuracy=outcomes,
             lost=(~outcomes & correct), gained=(outcomes & ~correct))
    runtime = {}
    for d,name in [("1","linear"),("3","cubic")]:
        positive = np.array([r[d]["positive"] for r in rows])
        uncut = np.array([r[d]["single"] for r in rows])
        floors = np.array([r[d]["minimum"] for r in rows])
        assert positive.shape==(len(rows),n,3)
        assert np.isfinite(floors).all() and np.array_equal(floors>0,positive)
        assert (positive|~uncut).all()
        assert (positive[:,:,0]|~positive[:,:,1]).all()
        assert (positive[:,:,0]|~positive[:,:,2]).all()
        assert all(r[d]["float_conflicts"]==0 for r in rows)
        assert (keep.all(2)|~positive[:,:,0]).all()
        x[name],x[name+"_row"],x[name+"_scalar"] = positive.transpose(2,0,1)
        x[name+"_uncut"] = uncut[:,:,0]
        x[name+"_row_uncut"] = uncut[:,:,1]
        runtime[d] = sum(r[d]["elapsed"] for r in rows)
    for row in rows:
        key = f'{row["source"]}/{row["seed"]}/{row["method"]}'
        for idx in range(n):
            check_cover(row,idx,witnesses,key)
    quartile = np.argsort(np.argsort(base["clearance"]))//(n//4)
    subsets = {"correct":correct,"wrong":~correct, **{f"q{i+1}":quartile==i for i in range(4)}}
    slices = {label:{m:stats(x[m][:,mask]) for m in ("retained","cubic","cubic_row","accuracy")}
              for label,mask in subsets.items()}
    result = dict(metrics={k:stats(v) for k,v in x.items()},strata=slices,
                  retained_at_probes=keep.sum((0,1)).tolist(),seconds=runtime,
                  max_logit_error=max(r["logit_error"] for r in full),
                  max_base_error=max(r["base_error"] for r in rows),
                  distinct_covered=len(set(winner[x["cubic"].any(0)].tolist())),
                  distinct_row=len(set(winner[x["cubic_row"].any(0)].tolist())),
                  cubic_over_linear=contrast(x["cubic"],x["linear"]),
                  cubic_over_scalar=contrast(x["cubic"],x["cubic_scalar"]))
    return x,result


def analyze(data,pilot,methods,previous=None):
    meta = data["meta"]
    topics = meta["mode"]=="joint_topics"
    news = meta["mode"]=="joint_news" or topics
    seeds = [2203,2341,2477,2593,2683] if news else SEEDS
    if topics:
        seeds = [2789,2887,3011,3163,3299]
    n = 128 if news else 256
    target_dev = 120 if news and not topics else 128
    steps = (2,4,8,12,16,20,24) + ((32,48,64) if topics else ())
    if news:
        assert previous is not None and methods==["plain","template","random"]
        ids = data["rows"]["articles"]
        assert [len(ids[k]) for k in ("train","dev","test")]==[128,160,192]
        assert len({key.split("/")[-1] for group in ids.values() for key in group})==480
        assert np.array_equal(np.bincount(meta["target"]),[96]*2 if topics else [48]*4)
        if topics:
            def articles(d):
                return {"/".join(key.split("/")[1:3]) for rows in d.values() for key in rows}
            assert articles(ids).isdisjoint(articles(previous[1]["rows"]["articles"]))
    assert meta["vocab"]==151936 and meta["depth"]==3 and meta["seeds"]==seeds
    assert meta["rev"]==pilot["meta"]["rev"]
    assert len(data["fits"])==len(seeds)*len(methods)
    fits = {(r["seed"],r["method"]):r for r in data["fits"]}
    test = np.array(meta["target"])
    assert len(test)==192
    summary = dict(task=dict(base=int(np.sum(meta["original"]==test))),run=data["done"])
    task = {}
    for arm in methods:
        runs = [fits[seed,arm] for seed in seeds]
        for r in runs:
            assert min(r["norms"])>0 and len(r["sha256"])==64
            assert [(p[0],p[1]) for p in r["dev_grid"]]==[
                (t,s) for t in steps for s in (.25,.5,.75,1.)]
            assert min(r["dev_grid"],key=lambda p:(abs(p[2]-target_dev),p[3]))==r["choice"]
        task[arm] = {k:np.array([r[k] for r in runs])==test for k in ("test","equal")}
        summary["task"][arm] = dict(dev=[r["choice"][:3] for r in runs],norms=[r["norms"] for r in runs],
                                  **{k:stats(v) for k,v in task[arm].items()})
    summary["task"]["paired"] = {arm:{k:contrast(x,task[methods[0]][k]) for k,x in task[arm].items()}
                                 for arm in methods[1:]}
    witnesses = []
    ids = set()
    for src in SOURCES:
        ids.update(k.split("/")[-1] for k in pilot["rows"][src]["keys"])
    assert len(ids)==16
    if news:
        for prior in previous:
            for src in SOURCES:
                ids.update(k.split("/")[-1] for k in prior["rows"][src]["keys"])
        assert len(ids)==(784 if topics else 528)
    combined = {k:[] for k in ("winner","targets","clearance")}
    for src in SOURCES:
        base = data["rows"][src]
        for key in combined:
            combined[key].extend(base[key])
        for k in base["keys"]:
            source,index,stop,digest = k.split("/")
            assert source==src and int(stop)>=40 and int(index)>=0
            assert len(digest)==64 and digest not in ids
            ids.add(digest)
        assert all(len(base[k])==n for k in ("keys","targets","winner","gap","tail","clearance"))
        assert np.isfinite([base[k] for k in ("gap","tail","clearance")]).all()
        assert np.min(base["clearance"])>0
        summary[src] = dict(base=panel_stats(base))
        values = {}
        for arm in methods:
            rows = [data["rows"][f"{src}/{seed}/{arm}"] for seed in seeds]
            for seed,r in zip(seeds,rows,strict=True):
                assert (r["seed"],r["method"],r["source"])==(seed,arm,src)
                assert r["budget"] == max(fits[seed,m]["norms"][1] for m in methods)*(1+1e-9)
            values[arm],summary[src][arm] = metrics(rows,base,witnesses)
        summary[src]["paired"] = {arm:{k:contrast(values[arm][k],values[methods[0]][k])
            for k in ("retained","accuracy","cubic","cubic_row","cubic_scalar","linear")}
            for arm in methods[1:]}
        if news:
            summary[src]["template_vs_random"] = {
                k:contrast(values["template"][k],values["random"][k])
                for k in ("cubic","cubic_row","retained")}
    assert len(ids)==(1040 if topics else 784 if news else 528)
    summary["overall"] = panel_stats(combined)
    assert len(set(w["id"] for w in witnesses))==len(witnesses)
    summary["covers"] = len(witnesses)
    return summary,witnesses


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--run",default="joint_main")
    parser.add_argument("--methods",nargs="+",default=["plain","template"])
    args = parser.parse_args()
    prev = [load(args.results/"joint_main.json")] if args.run!="joint_main" else []
    if args.run=="joint_topics":
        prev.append(load(args.results/"joint_news.json"))
    s,w = analyze(load(args.results/(args.run+".json")),load(args.results/"joint_pilot.json"),args.methods,prev)
    save(args.results/(args.run+"_summary.json"),s)
    compact(args.results/(args.run+"_covers.json"),w)
    print("Task",s["task"])
    print("Total",s["overall"],"covers",s["covers"])
    for src in SOURCES:
        print(src,s[src]["base"])
        for arm in args.methods:
            a = s[src][arm]
            print(arm,{k:v["count"] for k,v in a["metrics"].items()})
            print("Originally correct", {k:v["count"] for k,v in a["strata"]["correct"].items()})
        for arm,items in s[src]["paired"].items():
            for k,v in items.items():
                print(arm,k,round(v["mean"],4),np.round(v["interval"],4))
