"""Exact rational screening and constructive refutations on dyadic sufficient statistics."""
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from math import isqrt
from pathlib import Path
import time

from mech_local_check import inverse,quad
from mech_records import save

G = 1<<40


def root(x,up=False):
    assert x>=0
    v=x*G**2
    n=isqrt(v.numerator//v.denominator)
    return F(n+int(up and n*n<v),G)


def grid(x,up=False):
    v=x*G
    return (-(-v.numerator//v.denominator) if up else v.numerator//v.denominator)


def sign(x):
    return int(x>0)-int(x<0)


def order(a,b,r,s):
    assert min(r,s)>0
    if sign(a)!=sign(b):
        return sign(a-b)
    return sign(a)*sign(a*a*s-b*b*r)


def dot(a,q,b):
    return sum(u*v*w for u,row in zip(a,q) for v,w in zip(row,b))


def verify(data,primary,previous):
    m=data["meta"]
    z=m["grid"]
    assert z==1<<80 and m["eps"]>0
    assert m["rev"]==primary["meta"]["rev"]==previous["meta"]["rev"]
    assert m["unit"]==previous["meta"]["unit"]==primary["rows"]["discovery"]["native"]["best"]
    assert m["digests"]==previous["meta"]["digests"]==primary["rows"]["base"]["digests"]
    check={f["key"]:(f["sha256"],f["budget"]) for f in previous["fits"]}
    assert {str(f["seed"])+"/"+f["method"]:f["sha256"] for f in primary["fits"]}=={k:v[0] for k,v in check.items()}
    assert len(data["fits"])==len(check)==15 and len(data["rows"]["readout"])==256
    seen=set()
    for fit in data["fits"]:
        key=fit["key"]
        assert key not in seen and check[key]==(fit["sha256"],fit["budget"])
        seen.add(key)
        gram=fit["gram"]
        assert gram==[list(r) for r in zip(*gram)] and len(gram)==4
        inv=inverse(gram)
        b=F(fit["budget"],10**6)
        tr=sum(a*c for row,col in zip(gram,fit["outgram"]) for a,c in zip(row,col))
        assert 0<F(tr,z**4)<=b*b
        assert len(data["rows"][key])==256
        for i,((h,k),read) in enumerate(zip(data["rows"][key],data["rows"]["readout"],strict=True)):
            assert len(h)==len(k)==4
            y2,t2,yt,n,p,w2=read
            assert yt*yt<=y2*t2 and n*n<=y2*w2 and p*p<=t2*w2
            r,s=F(y2+m["eps"],z**2),F(t2+m["eps"],z**2)
            w=F(w2,z**4)
            a,c=F(n,z**3),F(p,z**3)
            hk=dot(h,inv,k)/z**2
            hh,kk=quad(h,inv)/z**2,quad(k,inv)/z**2
            assert hk*hk<=hh*kk and min(hh,kk,w)>0
            original=order(a,c,r,s)
            prev=previous["rows"][key][i]
            direction,d,u,sep,cap,change,low,hi=prev
            assert direction==sign(a-c) and d==int(abs(a-c)*(1<<30))
            old=(d-u)*low>cap*change
            assert not old or direction==original
            rec=screen(r,s,F(yt,z**2),F(y2,z**2),F(t2,z**2),a,c,w,hh,kk,hk,b,original)
            assert not (rec["refuted"] and (old or rec["accepted"]))
            if old or rec["accepted"]:
                actual=primary["rows"][key]
                assert original*(actual["margin"][i]-actual["ablated"][i])>0
            rec.update(id=f"{key}/{i}",old=old,original=original)
            yield rec


def screen(r,s,yt,y2,t2,a,c,w,hh,kk,hk,b,original):
    # r and s are the two *squared* unnormalized RMS denominators.
    ratio=root(r/s)
    assert ratio>0
    d=a-ratio*c
    hdiff=hh-2*ratio*hk+ratio**2*kk
    hsum=hh+2*ratio*hk+ratio**2*kk
    loss=b*root(w*hdiff,True)
    # Exact support of the linear term of the difference of squares.
    linear=2*b*root(y2*hh+ratio**4*t2*kk-2*ratio**2*yt*hk,True)
    square=abs(r-ratio**2*s)+linear+b*b*root(hdiff*hsum,True)
    f=root(r)-b*root(hh,True)
    l=max(F(0),root(s)-b*root(kk,True))
    v=max(F(0),f)+ratio*l
    cap=abs(c)+b*root(w*kk,True)
    upper=root(r,True)+b*root(hh,True)
    vals=[grid(abs(d)),grid(loss,True),grid(l),grid(v),grid(cap,True),grid(square,True),grid(upper,True)]
    gap,u,L,V,C,S,U=vals
    slack=(gap-u)*L*V-C*S*G
    accepted=slack>0
    assert not accepted or sign(d)==original
    strong=accepted and 640*slack>U*L*V
    # An explicit update of the form -original*t*w outer P(h-ratio*k).
    # Search only the unproved region. A success is a counterexample for this input.
    refuted=False
    scale=0
    if not accepted and hdiff>0 and original!=0:
        t=root(b*b/(w*hdiff))
        assert t*t*w*hdiff<=b*b
        x=-original*t*(hh-ratio*hk)
        y=-original*t*(hk-ratio*kk)
        new=order(a+x*w,c+y*w,r+2*x*a+x*x*w,s+2*y*c+y*y*w)
        refuted=new*original<=0
        if refuted:
            scale=grid(t)
    return dict(values=vals,accepted=accepted,strong=strong,refuted=refuted,scale=scale)


def main():
    rootdir=Path("results")
    data,primary,previous=[json.loads((rootdir/(name+".json")).read_bytes())
                          for name in ("pair_statistics","mech_main","mech_cert")]
    cases=list(verify(data,primary,previous))
    assert len(cases)==3840
    def counts(rows):
        out=Counter()
        for rec in rows:
            pos=rec["accepted"] or rec["old"]
            out.update(dict(n=1,old=int(rec["old"]),centered=int(rec["accepted"]),strong=int(rec["strong"]),
                         either=int(pos),refuted=int(rec["refuted"]),open=int(not (pos or rec["refuted"]))))
        return dict(out)
    by={key:counts([x for x in cases if key in x["id"].split("/")]) for key in ("plain","paired","random")}
    out=dict(total=counts(cases),by_arm=by,
             by_fit={v["key"]:counts([x for x in cases if x["id"].startswith(v["key"]+"/")]) for v in data["fits"]})
    print(out["total"],out["by_arm"])
    save(rootdir/"pair_decisions.json",dict(summary=out,grid=G,rows=cases))
    save(rootdir/"pair_lean.json",[dict(id=x["id"],gap=d,loss=u,lower=l,both=v,cap=c,sq=s,upper=f)
         for x in cases for d,u,l,v,c,s,f in [x["values"]]])


if __name__=="__main__":
    main()
