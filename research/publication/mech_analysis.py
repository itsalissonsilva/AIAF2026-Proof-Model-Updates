"""Reconstruct paired endpoints, intervention effects, numerical checks and selected examples."""
import json
from pathlib import Path
import sys

import numpy as np
from mech_records import save

ROOT = Path("results")
SEEDS = [3793,3881,4001,4099,4211]
ARMS = ["plain","paired","random"]


def load(key):
    return json.loads((ROOT/(key+".json")).read_text(encoding="utf8"))


def ci(delta):
    rng = np.random.default_rng(153981)
    n,m = delta.shape
    vals = []
    for _ in range(20):
        i = rng.integers(n,size=(500,n,1))
        j = rng.integers(m,size=(500,1,m))
        vals.extend(delta[i,j].mean((1,2)).tolist())
    return dict(mean=float(delta.mean()),interval=np.quantile(vals,[.025,.975]).tolist())


def paired(x):
    return ci(x.reshape(x.shape[0],-1,2).mean(2))


def array(x):
    return np.asarray(x)


def count(x):
    return int(np.sum(x))


def summarize(x):
    return dict(count=count(x),by_seed=x.sum(1).tolist(),total=int(x.size))


def validate_tasks(records,labels):
    assert len(labels)==192 and np.sum(labels)==96
    for row in records:
        assert [(x[0],x[1]) for x in row["grid"]]==[(step,scale)
            for step in (2,4,8,12,16,20,24,32) for scale in (.25,.5,.75,1.)]
        assert min(row["grid"],key=lambda x:(abs(x[2]-128),x[3]))==row["choice"]
        assert row["norm"]>0 and len(row["sha256"])==64
    task = {k:array([r[k] for r in records])==labels for k in ("test","equal")}
    return task,dict(**{k:summarize(x) for k,x in task.items()},
                     dev=[r["choice"][2] for r in records],norms=[r["norm"] for r in records])


def measures(base,minus,records,targets):
    e = array(base["margin"])-minus
    m = array([r["margin"] for r in records])
    n = array([r["ablated"] for r in records])
    new = m-n
    stable = array([r["winner"] for r in records])==array(base["winner"])
    correct = targets==array(base["winner"])
    reversal = (e*new<0)&(abs(e)>=.05)&(abs(new)>=.05)
    large = abs(new-e)>=.1
    decisive = (array(base["margin"])>0)&(minus<0)
    flipped = (m>0)&(n<0)
    x = dict(stable=stable,stable_correct=stable&correct,post_correct=array([r["winner"] for r in records])==targets,
             reversed_all=reversal,reversed_stable=stable&reversal,reversed_correct=stable&correct&reversal,
             large_stable=stable&large,large_correct=stable&correct&large,
             stable_removed_preference_change=stable&(n*minus<0),
             retained_flip=decisive&flipped,stable_lost_flip=stable&decisive&~flipped)
    return x,new


def check_replay(record,base,ab):
    check = record["check"]
    ix = check["indices"]
    errors = []
    for sample,source,k,w in [("ref",base,"margin","winner"),("minus",ab,"margin","winner"),
                              ("new",record,"margin","winner"),("other",record,"ablated","removed_winner")]:
        assert np.array_equal(check[sample]["winner"],array(source[w])[ix])
        errors.append(float(np.max(abs(array(check[sample]["margin"])-array(source[k])[ix]))))
    return max(errors)


def analyze(data):
    r = data["rows"]
    assert data["meta"]["seeds"]==SEEDS and data["meta"]["arms"]==ARMS
    assert len(data["fits"])==15
    base,ab = r["base"],r["native"]
    prompts = r["prompts"]
    assert len(set(p["text"] for p in prompts))==len(prompts)==256
    for p,q in zip(prompts[::2],prompts[1::2]):
        assert p["pair"]==q["pair"] and (p["target"],p["rival"])==(q["rival"],q["target"])
    t = array([p["target"] for p in prompts])
    w = array(base["winner"])
    minus = array(ab["margin"])
    e = array(base["margin"])-minus
    labels = array(r["task"]["labels"])
    assert len(set(k for group in r["task"]["keys"].values() for k in group))==480
    for name,c in r["discovery"].items():
        if name!="matched":
            assert c["best"]==max(c["trials"],key=lambda v:v["mean_abs"])
    summary = dict(correct=count(t==w),unique=len(set(w)),eligible=count(abs(e)>=.05),
        positive=count(e>=.05),negative=count(e<=-.05),decisive=count((array(base["margin"])>0)&(minus<0)),
        removed_changed=count(w!=ab["winner"]),unit=r["discovery"]["native"]["best"],
        errors=base["errors"],unadapted=count(labels==r["task"]["original"]),controls={},fits={})
    for name in r["discovery"]:
        effect = array(base["margin"])-array(r[name]["margin"])
        summary["controls"][name] = dict(mean_abs=float(abs(effect).mean()),median_abs=float(np.median(abs(effect))),
            mean_read_norm=float(np.mean(r[name]["size"])),native_advantage=paired((abs(e)-abs(effect))[None,:]))
    print("BASE",summary)
    all_measures = {}
    errors = []
    for arm in ARMS:
        fits = [f for f in data["fits"] if f["method"]==arm]
        assert [f["seed"] for f in fits]==SEEDS
        task,stats = validate_tasks(fits,labels)
        updates = [r[f"{seed}/{arm}"] for seed in SEEDS]
        for seed,u in zip(SEEDS,updates):
            norms = [x["norm"] for x in data["fits"] if x["seed"]==seed]
            assert u["budget"]==np.ceil(max(norms)*1e6+1)/1e6
            if u["check"]:
                errors.append(check_replay(u,base,ab))
        computed,new = measures(base,minus,updates,t)
        stats.update({key:summarize(v) for key,v in computed.items()})
        stats["max_effect_shift"] = float(np.max(abs(e-new)))
        all_measures[arm] = {**computed,**task}
        summary["fits"][arm] = stats
        print(arm,{k:v["count"] for k,v in stats.items() if isinstance(v,dict)},stats["max_effect_shift"])
    summary["paired_minus_plain"] = {k:(ci if k in ("test","equal") else paired)(
        all_measures["paired"][k].astype(float)-all_measures["plain"][k])
        for k in ("test","equal","stable","large_stable","reversed_correct")}
    stress = r["stress"]
    assert stress["norm"]<=stress["budget"]
    rec = stress["response"]
    stress_err = check_replay(dict(**rec,check=stress["check"]),base,ab)
    errors.append(stress_err)
    j = stress["target_index"]
    x,f = measures(base,minus,[rec],t)
    summary["stress"] = dict(j=j,norm=stress["norm"],budget=stress["budget"],before=float(e[j]),
        after=float(f[0,j]),intact_gap=float(base["gap"][j]),max_shift=stress["max_intact_shift"],
        retained=count(x["stable"]),reversed_correct=count(x["reversed_correct"]),
        replay_error=stress_err,prompt=prompts[j]["text"])
    summary["max_replay_error"] = max(errors)
    print("STRESS",summary["stress"],"max replay",max(errors))
    save(ROOT/"mech_main_summary.json",summary)
    return all_measures


def audit_cert(data,proof,metrics):
    r = data["rows"]
    assert proof["meta"]["digests"]==r["base"]["digests"]
    assert proof["meta"]["unit"]==r["discovery"]["native"]["best"]
    assert len(proof["fits"])==15
    assert {x["key"]:x["sha256"] for x in proof["fits"]}=={
        str(x["seed"])+"/"+x["method"]:x["sha256"] for x in data["fits"]}
    for x in proof["fits"]:
        assert x["budget"]==round(r[x["key"]]["budget"]*1e6)
    witnesses = []
    stats = {}
    vals = {}
    for arm in ARMS:
        masks = []
        for seed in SEEDS:
            key = f"{seed}/{arm}"
            evidence = proof["rows"][key]
            assert len(evidence)==256
            rec = r[key]
            flags = []
            for idx,(sign,d,u,sep,cap,change,lower,upper) in enumerate(evidence):
                assert 0<=u<=sep and upper>0 and sign in (-1,0,1)
                assert abs(d/(1<<30)-abs(r["base"]["exact_input"]["numerator"][idx]))<1e-6
                assert max(d,u,sep,cap,change,lower,upper)<1<<60
                corrected=(d-u)*lower>cap*change
                strong=corrected and 640*((d-u)*lower-cap*change)>lower*upper
                if d>u:
                    assert sign*rec["numerator"][idx]>0
                if corrected:
                    before=r["base"]["margin"][idx]-r["native"]["margin"][idx]
                    after=rec["margin"][idx]-rec["ablated"][idx]
                    assert min(before*sign,after*sign)>0
                    if strong:
                        assert min(before*sign,after*sign)>.05
                witnesses.append(dict(id=f"{key}/{idx}",d=d,u=u,separate=sep,cap=cap,change=change,lower=lower,upper=upper))
                flags.append([d>u,d>sep,corrected,strong])
            masks.append(flags)
        vals[arm] = dict(zip(["paired","separate","corrected","strong"],array(masks).transpose(2,0,1)))
        stats[arm] = {k:summarize(v) for k,v in vals[arm].items()}
        stats[arm]["advantage"] = paired(vals[arm]["paired"].astype(float)-vals[arm]["separate"])
        print("CERT",arm,stats[arm])
    stats["paired_minus_plain"] = {k:paired(v.astype(float)-vals["plain"][k]) for k,v in vals["paired"].items()}
    assert len(set(v["id"] for v in witnesses))==len(witnesses)==3840
    save(ROOT/"mech_witnesses.json",witnesses)
    save(ROOT/"mech_cert_summary.json",stats)


def audit_query(main,data):
    r,original = data["rows"],main["rows"]
    assert data["meta"]["unit"]==original["discovery"]["native"]["best"]
    assert data["meta"]["test"]==original["task"]["labels"]
    base = r["base"]
    for name,values in [("margin",original["base"]["margin"]),("ablated",original["native"]["margin"])]:
        assert np.allclose(base[name],values,atol=1e-5)
    t = array([v["target"] for v in original["prompts"]])
    minus = array(base["ablated"])
    q0 = array(base["amplitude"])
    groups = {}
    for name in ("zero","negative","control","trained"):
        records = [r[str(seed)] for seed in SEEDS] if name=="trained" else [r[name]]
        x,new = measures(base,minus,records,t)
        q = array([row["amplitude"] for row in records])
        x["query_sign_stable_output"] = (q*q0<0)&x["stable"]
        x["both_reversed_correct"] = (q*q0<0)&x["reversed_correct"]
        x["lost_effect_correct"] = x["stable_correct"]&(abs(array(base["margin"])-minus)>=.05)&(abs(new)<.005)
        groups[name] = {k:summarize(v) for k,v in x.items()}
        print("QUERY",name,{k:v["count"] for k,v in groups[name].items()})
    assert np.max(abs(array(r["zero"]["amplitude"])))==0
    assert np.array_equal(r["zero"]["margin"],r["zero"]["ablated"])
    task,stats = validate_tasks(data["fits"],array(data["meta"]["test"]))
    assert [f["seed"] for f in data["fits"]]==SEEDS
    errors = []
    examples_out = []
    for seed in SEEDS:
        rec = r[str(seed)]
        ix = rec["indices"]
        if not ix:
            continue
        check = rec["folded"]
        for k in ("margin","ablated","amplitude"):
            errors.append(float(np.max(abs(array(rec[k])[ix]-check[k]))))
        assert np.array_equal(array(rec["winner"])[ix],check["winner"])
        for j,i in enumerate(ix):
            e = base["margin"][i]-minus[i]
            new_e = check["margin"][j]-check["ablated"][j]
            examples_out.append(dict(seed=seed,index=i,before=float(e),after=float(new_e),
                  query_before=float(q0[i]),query_after=check["amplitude"][j],prompt=original["prompts"][i]["text"],
                  winner=int(t[i]),base_gap=base["gap"][i],post_gap=check["gap"][j]))
    examples_out.sort(key=lambda x:(x["before"]*x["after"]<0,min(abs(x["before"]),abs(x["after"]))),reverse=True)
    out = dict(groups=groups,task=stats,examples=examples_out,max_folded_error=max(errors))
    print("QUERY TEST",stats,"max_error",max(errors),"example",examples_out[:1])
    save(ROOT/"mech_query_summary.json",out)


if __name__=="__main__":
    main = load("mech_main")
    metrics = analyze(main)
    if "cert" in sys.argv:
        audit_cert(main,load("mech_cert"),metrics)
    if "query" in sys.argv:
        audit_query(main,load("mech_query"))
