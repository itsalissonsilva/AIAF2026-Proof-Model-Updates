"""Offline reconstruction of native checkpoint selection, task comparisons and full replays."""
import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from mech_records import recover,save

D=Path("results")
OLD=1549
REVS={"small":"2fc06364715b967f1860aea9cf38778875588b17","large":"15852e8c16360a2fea060d615a32b45270f8a8fc"}


def load(name):
    with gzip.open(D/(name+".json.gz"),"rt",encoding="utf8") as f:
        return json.load(f)


def collect(path):
    obj=recover(Path(path))
    name=obj["meta"]["mode"]
    assert name.startswith("native_") and name.replace("_","").isalnum()
    raw=json.dumps(obj,allow_nan=False,separators=(",",":")).encode()
    target=D/(name+".json.gz")
    target.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    assert load(name)==obj
    return name


def ci(delta):
    a,b=delta.shape
    rng=np.random.default_rng(150212)
    i=rng.multinomial(a,np.ones(a)/a,10000)
    j=rng.multinomial(b,np.ones(b)/b,10000)
    vals=((i@delta)*j).sum(1)/(a*b)
    return [float(delta.mean()),*np.quantile(vals,[.025,.975]).tolist()]


def effect(row):
    return row[2]-row[3]


def counts(data):
    return dict(total=len(data),fits=len({e["key"] for e in data}),seeds=len({e["seed"] for e in data}),
                lists=len({e["i"]//6 for e in data}),prompts=len({e["i"] for e in data}),
                coordinates=len({e["unit"] for e in data}),old=sum(e["unit"]==OLD for e in data),
                by_unit=dict(Counter(str(e["unit"]) for e in data)))


def analyze(name):
    obj=load(name)
    m,r,fits=obj["meta"],obj["rows"],obj["fits"]
    size="small" if m["width"]==1024 else "large"
    assert m["rev"]==REVS[size] and m["mode"]==name
    assert len({f["choice"][-1] for f in fits})==len(fits)==len(m["seeds"])*len(m["ranks"])
    assert m["steps"]==[2,4,8,12,16,20,24,32,48,64]
    units=m["units"]
    assert len(set(units))==len(units) and units[0]==OLD
    final=m["list_seed"]==482319
    if final and not name.startswith("native_wide_"):
        assert units==[1549,1548,1544] and m["seeds"]==list(range(9211,9227))
        assert m["ranks"]==[[4,.006]]
    else:
        scores=np.array(r["scores"])
        assert len(units)==64 and len(scores)==2048 and np.isfinite(scores).all()
        assert [OLD]+[int(i) for i in np.argsort(-scores) if i!=OLD][:63]==units
    ps=r["prompts"]
    assert len(ps)==len({x["text"] for x in ps})==576
    for x in ("mech_main","mech_extension","read_replication","confirm_read","pair_holdout"):
        past=json.loads((D/(x+".json")).read_bytes())["rows"]["prompts"]
        assert not {p["text"] for p in past}.intersection(p["text"] for p in ps)
    for i,p in enumerate(ps):
        assert (p["draw"],p["swap"],p["style"])==(i//6,i//3%2,i%3)
        assert ps[i+(-3 if p["swap"] else 3)]["target"]==p["rival"]
    task=r["task"]
    assert [len(task[k]) for k in ("train","dev","test","fresh")]==[128,160,192,320]
    for field in (0,2):
        assert len({x[field] for v in task.values() for x in v})==800
    target=np.array([p["target"] for p in ps])
    parts=["test","fresh"]
    def correct(pred):
        v={}
        for part in parts:
            y=np.array([x[1] for x in task[part]])
            assert y.sum()*2==len(y)==len(pred[part]) and set(pred[part])<={0,1}
            v[part]=(np.array(pred[part])==y).astype(int)
        return v
    audited="base_direct" in r
    labels_disagree=Counter()
    def checked(cached,direct):
        if direct is None:
            return correct(cached)
        for part in parts:
            labels_disagree[part]+=int((np.array(cached[part])!=direct[part]).sum())
        return correct(direct)
    tables={"base":checked(r["base_task"],r.get("base_direct"))}
    if audited:
        original=load("native_"+size)
        prior=original["rows"]
        assert task==prior["task"]
        if final:
            repeat=load("native_again_"+size)
            assert not {p["text"] for p in repeat["rows"]["prompts"]}.intersection(p["text"] for p in ps)
        else:
            assert m["units"]==original["meta"]["units"]
        assert not {p["text"] for p in prior["prompts"]}.intersection(p["text"] for p in ps)
    max_seq=0.
    rejected=[]
    def valid(data):
        x=np.array(data["values"])
        assert x.shape==(576,3+len(units)) and np.isfinite(x).all()
        assert np.min(x[:,1])>=0 and data["error"]<.002 and data["recon"]<.0001
        return x
    base=valid(r["base"])
    tables["base"]["retrieval"]=(base[:,0]==target).astype(int)
    def totals(key):
        return [int(tables[key][k].sum()) for k in parts+["retrieval"]]
    frozen=totals("base")
    rows={}
    events=[]
    maximum=0.
    for f in fits:
        seed,rank=f["seed"],f["rank"]
        assert seed in m["seeds"] and [rank,f["lr"]] in m["ranks"]
        key=f"{seed}/{rank}"
        assert key not in rows and [x[0] for x in f["grid"]]==m["steps"]
        assert f["choice"]==min(f["grid"],key=lambda z:(-z[1],z[2],z[0]))
        data=base64.b64decode(r[key+"/weights"],validate=True)
        assert hashlib.sha256(data).hexdigest()==f["choice"][-1]
        vals=np.frombuffer(data,dtype="<f4").astype(float)
        w=m["width"]*rank
        a,b=vals[:w].reshape(rank,-1),vals[w:].reshape(-1,rank)
        assert a.shape==(rank,m["width"]) and b.shape==(2048,rank)
        norm=float(np.sqrt(np.sum((a@a.T)*(b.T@b))))
        assert abs(norm-f["norm"])<1e-6
        product=valid(r[key])
        direct=r.get(key+"/direct")
        assert bool(direct)==audited
        tables[key]=checked(f["accuracy"],direct["task"] if audited else None)
        if audited:
            cross={tuple(idx):(ref,post) for idx,ref,post in direct["recurrence"]}
            assert len(cross)==len(direct["recurrence"])==len(r[key]["replay"])
        tables[key]["retrieval"]=(product[:,0]==target).astype(int)
        both=(product[:,0]==target)&(base[:,0]==target)
        e0=base[:,2:3]-base[:,3:]
        e1=product[:,2:3]-product[:,3:]
        strong=(e0*e1<0)&(np.minimum(abs(e0),abs(e1))>=.048)&both[:,None]
        expected={(int(i),units[j]) for i,j in zip(*np.where(strong))}
        expected.update([(0,units[0]),(1,units[1]),(2,units[-1])])
        tested=set()
        n=0
        for (i,u),ref,post,read,rest in r[key]["replay"]:
            assert (i,u) in expected and (i,u) not in tested
            tested.add((i,u))
            j=units.index(u)
            for t,x in [(ref,base),(post,product)]:
                assert t[0]==x[i,0]
                err=np.max(abs(np.array(t[1:4])-x[i,[1,2,3+j]]))
                maximum=max(maximum,float(err))
                assert err<.002,(key,i,u,err)
            p,q=effect(ref),effect(post)
            ablated=[]
            if audited:
                g,h=cross[i,u]
                assert g[0]==ref[0] and h[0]==post[0]
                max_seq=max(max_seq,g[4],g[5],h[4],h[5],abs(effect(g)-p),abs(effect(h)-q))
                assert max_seq<.002
                ablated=[int(g[1]),int(h[1])]
            if ref[0]==post[0]==target[i] and p*q<0 and min(abs(p),abs(q))>=.05:
                if audited and not (p*effect(g)>0 and q*effect(h)>0 and min(abs(effect(g)),abs(effect(h)))>=.05):
                    rejected.append([key,i,u])
                    continue
                n+=1
                events.append(dict(key=key,seed=seed,rank=rank,unit=u,h=u//128,c=u%128,i=i,
                             winner=int(target[i]),gap=[ref[1],post[1]],base=p,post=q,ablated=ablated,
                             read=effect(read),rest=effect(rest),query=[ref[4],post[4]],
                             changed_query=ref[4]*post[4]<0,text=ps[i]["text"],answer=ps[i]["answer"],
                             rival=ps[i]["other"]))
        assert tested==expected
        rows[key]=dict(step=f["choice"][0],dev=f["choice"][1],norm=norm,scores=totals(key),
                       eligible=int(both.sum()),events=n,
                       shifts=int(((abs(e1-e0)>=.1)&both[:,None]).sum()))
    for key,row in rows.items():
        ref=totals(key.split("/")[0]+"/4")
        row["passes"]=all(row["scores"][i]>=max(frozen[i],ref[i]) for i in (0,1))
        if size=="small":
            row["passes"]&=row["scores"][0]*24>=3029
        row["retrieval_ok"]=row["scores"][2]>=frozen[2]
    out=dict(frozen=frozen,by_fit=rows,events=events,worst_replay=maximum,all_events=counts(events),
             audited=audited,label_disagreements=labels_disagree,worst_recurrence=max_seq,rejected=rejected)
    for tier in ("task","both"):
        sub=[x for x in events if rows[x["key"]]["passes"] and (tier=="task" or rows[x["key"]]["retrieval_ok"])]
        out[tier]=dict(**counts(sub),read=sum(x["read"]*x["base"]<0 and abs(x["read"])>=.05 for x in sub),
                       rest=sum(x["rest"]*x["base"]<0 and abs(x["rest"])>=.05 for x in sub))
    out["by_rank"]={}
    for rank,_ in m["ranks"]:
        keys=[f"{seed}/{rank}" for seed in m["seeds"]]
        res=dict(passed=sum(rows[k]["passes"] for k in keys),both=sum(rows[k]["passes"] and rows[k]["retrieval_ok"] for k in keys))
        for k in parts+["retrieval"]:
            x=np.stack([tables[key][k] for key in keys])
            delta=x-tables["base"][k]
            if k=="retrieval":
                delta=delta.reshape(len(keys),96,6).mean(2)
            res[k]=dict(correct=int(x.sum()),n=int(x.size),delta=ci(delta))
        sub=[v for v in events if v["rank"]==rank]
        flag=np.zeros((len(keys),576),int)
        for e in sub: flag[keys.index(e["key"]),e["i"]]=1
        res.update(events=counts(sub),n_any=int(flag.sum()),rate=ci(flag.reshape(len(keys),96,6).mean(2)))
        out["by_rank"][str(rank)]=res
    print(name,"frozen",frozen,"max",maximum,flush=True)
    for k,v in rows.items():
        print(k,v["step"],round(v["norm"],2),v["scores"],v["events"],v["passes"],v["retrieval_ok"])
    print({k:out[k] for k in ["all_events","task","both"]})
    save(D/(name+"_summary.json"),out)


if __name__=="__main__":
    assert __debug__
    for name in sys.argv[1:]:
        analyze(collect(name) if name.endswith(".log") else name)
