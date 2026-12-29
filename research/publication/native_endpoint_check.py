"""Exact comparisons on encoded, fixed traces from the natural query fits."""
import json,sys,math,base64
from collections import Counter
from fractions import Fraction as F
import numpy as np
from native_analysis import collect,D,load,save,REVS
from native_manifest import manifest


def bounds(x,s,n,eps,z):
    # sqrt(n) times the signed numerator over the unnormalized RMS denominator.
    den=(s+eps)*z**4
    num=x*x*n
    assert den>0
    g=1<<44
    lower=math.isqrt(num*g*g//den)
    upper=lower+int(lower*lower*den<num*g*g)
    assert lower**2*den<=num*g*g<=upper**2*den
    return (F(lower,g),F(upper,g)) if x>=0 else (-F(upper,g),-F(lower,g))


def winner(h,d,scale,top,target):
    i,p,q,shift,ymax=top
    assert i==target and p>q and d*h*ymax<=1<<53
    assert min(h,ymax)>0 and max(h,ymax)<=1<<21
    # Two rounding errors, each bounded by d*((h+ymax)/2+1/4).
    left=2*(p-q)-d*(2*h+2*ymax+1)
    return left,F(left,2)*F(2)**(-shift-scale)


def main(size,final=False,strict=False,extra=False):
    assert sum((final,strict,extra))<=1
    prefix="native_extra_" if extra else "native_strict_" if strict else "native_witness_" if final else "native_cert_"
    name_cert=prefix+size
    obj=load(name_cert)
    assert obj["meta"]["mode"]==name_cert
    m=obj["meta"]
    n,z=m["width"],m["grid"]
    assert z==1<<80 and n in (1024,2048) and m["rev"]==REVS[size] and m["vocab"]==248320
    studies={}
    panels=["native_final_"] if final else ["native_","native_again_"]
    if strict:panels.append("native_wide_")
    if extra:
        assert size=="large"
        panels=["native_opportunity_"]
    for panel in panels:
        name=panel+size
        data=load(name)
        summary=json.loads((D/(name+"_summary.json")).read_bytes())
        if extra:
            parent=load("native_final_large")
            assert data["fits"]==parent["fits"]
            studies[tuple(data["meta"]["list_seeds"])]=(parent,summary)
        else:
            studies[data["meta"]["list_seed"]]=(data,summary)
    proof=[]
    if extra:
        from native_extra import cases
        rows=cases()
    elif strict:
        from native_strict import cases
        rows=cases(size)
    elif final:
        from native_witness import cases
        rows=cases(size)
    else:
        rows=manifest(size)
    assert len(rows)==len(obj["fits"])
    for (panel,seed,rank,step,queries),fit in zip(rows,obj["fits"],strict=True):
        key=f"{seed}/{rank}"
        source,summary=studies[tuple(panel) if extra else panel]
        original,=[f for f in source["fits"] if f["seed"]==seed and f["rank"]==rank]
        assert fit==dict(key=key,step=step,sha=original["choice"][-1],listseed=panel)
        assert step==original["choice"][0]
        blob=base64.b64decode(source["rows"][key+"/weights"])
        b=np.frombuffer(blob,dtype="<f4")[n*rank:].reshape(2048,rank)
        for (i,u),w in zip(queries,obj["rows"][key],strict=True):
            assert (i,u)==(w["index"],w["unit"])
            event,=[e for e in summary["events"] if e["key"]==key and i==e["i"] and u==e["unit"]]
            assert w["target"]==event["winner"]
            assert w["output_row"]==[int(float(x)*z) for x in b[u]]
            p,delta,q=w["z"]
            assert sum(x*y for x,y in zip(w["input_products"],w["output_row"],strict=True))==delta
            assert p*q!=0 and p*w["amplitude"][0]>0 and q*w["amplitude"][1]>0
            exact=p*z+delta
            assert exact*q>0 and (exact*p<0)==(event["query"][0]*event["query"][1]<0)
            vv=[bounds(x,s,n,m["eps"],z) for x,s in w["moments"]]
            effects=[]
            for j,k in [(0,"base"),(2,"post")]:
                lo,hi=vv[j][0]-vv[j+1][1],vv[j][1]-vv[j+1][0]
                assert lo<=hi and max(abs(float(x)-event[k]) for x in (lo,hi))<.002
                effects.append([lo,hi])
            a,c=effects
            reversal=(a[0]>F(1,20) and c[1]<-F(1,20)) or (a[1]<-F(1,20) and c[0]>F(1,20))
            gaps=[winner(m["qmax"],n,m["shift"],x,w["target"]) for x in w["top"]]
            proof.append(dict(key=key,id=i,unit=u,query_flip=exact*p<0,read_reversal=reversal,
                  winner=all(x[0]>0 for x in gaps),lower=[float(x[1]) for x in gaps],
                  effects=[[str(v) for v in e] for e in effects]))
    totals=dict(n=len(proof),reversal=sum(int(x["read_reversal"]) for x in proof),
                winner=sum(x["winner"] for x in proof),flipped=sum(x["query_flip"] for x in proof),
                joint=sum(x["winner"] and x["read_reversal"] for x in proof))
    print(size,totals)
    save(D/(name_cert+"_summary.json"),dict(totals=totals,proofs=proof))


if __name__=="__main__":
    assert __debug__
    for path in sys.argv[1:]:
        name=collect(path) if path.endswith(".log") else path
        main(name.split("_")[-1],name.startswith("native_witness_"),name.startswith("native_strict_"),
             name.startswith("native_extra_"))
