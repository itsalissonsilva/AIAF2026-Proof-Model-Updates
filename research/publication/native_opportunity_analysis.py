"""Conditional 2B diagnostic on four new list panels. Reuse the final fit decisions."""
import sys,json
import numpy as np
from native_analysis import load,D,save,effect,collect,counts,ci
from collections import Counter


def main():
    name="native_opportunity_large"
    run=load(name)
    src=load("native_final_large")
    control=json.loads((D/"native_final_large_evaluation.json").read_bytes())
    unit=control["primary"]
    m=run["meta"]
    for field in ("rev","model","seeds","steps","width","ranks"):
        assert m[field]==src["meta"][field]
    assert m["units"]==[unit]==[1544] and m["list_seeds"]==list(range(581121,581125))
    assert run["fits"]==src["fits"]
    r=run["rows"]
    assert r["task"]==src["rows"]["task"]
    sample=r["prompts"]
    texts={p["text"] for p in sample}
    assert len(texts)==len(sample)==2304
    for pre in ("","again_","final_"):
        assert not texts.intersection(p["text"] for p in load("native_"+pre+"large")["rows"]["prompts"])
    for i,p in enumerate(sample):
        assert (p["draw"],p["swap"],p["style"])==(i//6,i//3%2,i%3)
        assert sample[i+(-3 if p["swap"] else 3)]["target"]==p["rival"]
    def matrix(data):
        x=np.array(data["values"])
        assert x.shape==(2304,4) and np.isfinite(x).all()
        assert data["error"]<.002 and data["recon"]<.0001 and np.min(x[:,1])>=0
        return x
    target=np.array([p["target"] for p in sample])
    x=matrix(r["base"])
    ok=x[:,0]==target
    def passing(threshold):
        return np.flatnonzero(ok&(abs(x[:,2]-x[:,3])>=threshold)).tolist()
    ids=passing(.05)
    assert ids==r["indexes"]
    expected=sorted(set(passing(.048))|{0,1,2})
    events=[]
    gains=[]
    fits={}
    error=0.
    strong=None
    for seed in m["seeds"]:
        key=str(seed)+"/4"
        data=r[key]
        y=matrix(data)
        score=int((y[:,0]==target).sum())
        gains.append((y[:,0]==target).astype(int)-ok.astype(int))
        prior=control["fits"][key]["qualified"]
        assert len(data["replay"])==len(data["recurrence"])==len(expected)
        count=0
        frozen=[]
        for i,a,b in zip(expected,data["replay"],data["recurrence"],strict=True):
            idx,ref,post,term,rest=a
            j,g,h=b
            assert j==idx==[i,unit]
            for row,line,seq in ((x[i],ref,g),(y[i],post,h)):
                assert row[0]==line[0]==seq[0]
                error=max(error,float(abs(row[1:]-line[1:4]).max()),abs(effect(line)-effect(seq)),seq[4],seq[5])
                assert error<.002
            p,q=effect(ref),effect(post)
            if ref[0]!=target[i] or min(abs(p),abs(effect(g)))<.05 or p*effect(g)<=0:continue
            frozen.append(i)
            if post[0]!=target[i] or min(abs(q),abs(effect(h)))<.05 or q*effect(h)<=0 or p*q>=0:continue
            count+=1
            events.append(dict(key=key,seed=seed,rank=4,unit=unit,i=i,base=p,post=q,query=[ref[4],post[4]],
                     winner=int(target[i]),gap=[ref[1],post[1]],answer=sample[i]["answer"],rival=sample[i]["other"],
                     text=sample[i]["text"],term=effect(term),rest=effect(rest),ablated=[g[1],h[1]]))
        if strong is None:strong=frozen
        assert strong==frozen
        fits[key]=dict(correct=score,prior=prior,strict=prior and score>=int(ok.sum()),events=count,
                       both=int(((y[:,0]==target)&ok).sum()))
    assert strong==ids
    out=dict(n=len(sample),frozen=int(ok.sum()),opportunities=len(ids),opportunity_lists=len(set(i//6 for i in ids)),
             by_panel=[sum(i//576==j for i in ids) for j in range(4)],replay_error=error,by_fit=fits,events=events)
    out["vs_base"]=ci(np.stack(gains).reshape(16,384,6).mean(2))
    out["opportunity_mix"]={k:dict(Counter(str(sample[i][k]) for i in ids)) for k in ("noun","style","n")}
    print({k:v for k,v in out.items() if k not in ("by_fit","events")})
    for field in ("all","prior","strict"):
        keys={k for k,v in fits.items() if field=="all" or v[field]}
        ev=[e for e in events if e["key"] in keys]
        def reproduces(e,k):return e["base"]*e[k]<0 and abs(e[k])>=.05
        out[field]=dict(**counts(ev),accepted=len(keys),opportunities=len(ids)*len(keys),
                         read=sum(reproduces(e,"term") for e in ev),rest=sum(reproduces(e,"rest") for e in ev),
                         changed=sum(e["ablated"][0]!=e["ablated"][1] for e in ev),
                         ablated_correct=sum(e["ablated"]==[e["winner"]]*2 for e in ev),
                         positive_before=sum(e["base"]>0 for e in ev),
                         sign=sum(e["query"][0]*e["query"][1]<0 for e in ev))
        print(field,out[field])
    examples=[e for e in events if fits[e["key"]]["strict"]]
    if examples:
        e=max(examples,key=lambda a:min(abs(a["base"]),abs(a["post"])))
        print(e,fits[e["key"]],control["fits"][e["key"]])
    save(D/(name+"_summary.json"),out)


if __name__=="__main__":
    assert __debug__
    if len(sys.argv)>1:assert collect(sys.argv[1])=="native_opportunity_large"
    main()
