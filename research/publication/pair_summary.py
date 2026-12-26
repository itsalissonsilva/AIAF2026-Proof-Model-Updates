"""Replay every family decision from the two Gram matrices and dyadic observations."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from fractions import Fraction as F
from pair_dual import cases, verify
from pair_decisions import G,root,order
from mech_records import save


def positive(mat,strict=True):
    a=[list(map(F,row)) for row in mat]
    assert a and a==[list(row) for row in zip(*a)]
    for i,row in enumerate(a):
        p=row[i]
        if p==0 and not strict:
            assert all(x==0 for x in row[i:])
            continue
        assert p>0
        for v in a[i+1:]:
            k=v[i]/p
            for j in range(i,len(a)):
                v[j]-=k*row[j]


def main():
    rootdir=Path("results")
    raw,dec,answers,lean=[json.loads((rootdir/(k+".json")).read_bytes())
                          for k in ("pair_statistics","pair_decisions","pair_proofs","pair_lean")]
    for fit in raw["fits"]:
        positive(fit["gram"])
        positive(fit["outgram"],False)
    out=defaultdict(Counter)
    records=[]
    used=set()
    for (key,p),row,wit in zip(cases(raw),dec["rows"],lean,strict=True):
        assert key==row["id"]==wit["id"]
        r,s,y,t,yt,a,c,w,h,k,hk,b,o=p
        assert o!=0 and o==row["original"]
        positive([[w,a,c],[a,y,yt],[c,yt,t]])
        d,u,l,v,cap,sq,upper=row["values"]
        assert [wit[k] for k in ("gap","loss","lower","both","cap","sq","upper")]==row["values"]
        slack=(d-u)*l*v-cap*sq*G
        assert row["accepted"]==(slack>0) and row["strong"]==(640*slack>upper*l*v)
        assert not row["old"] or row["accepted"]
        if row["accepted"]:
            kind="centered"
        elif row["refuted"]:
            q=root(r/s)
            tau=-o*F(row["scale"],G)
            assert tau*tau*w*(h+q*q*k-2*q*hk)<=b*b
            x=tau*(h-q*hk)
            z=tau*(hk-q*k)
            assert o*order(a+x*w,c+z*w,r+2*x*a+x*x*w,s+2*z*c+z*z*w)<=0
            kind="rank_one"
        else:
            used.add(key)
            ans=answers[key]
            if ans:
                assert len(ans)==1 and verify(p,ans)
            kind=next(iter(ans),"open")
        seed,arm,index=key.split("/")
        for group in ("all",arm,seed+"/"+arm):
            out[group].update([kind])
            out[group].update(dict(n=1,accepted=int(kind in ("centered","proof")),refuted=int(kind in ("rank_one","edit"))))
        records.append([key,kind])
    assert len(records)==len(set(k for k,v in records))==3840 and used==answers.keys()
    print({k:v for k,v in out.items() if "/" not in k})
    save(rootdir/"pair_summary.json",dict(totals=out,decisions=records))


if __name__=="__main__":
    assert __debug__
    main()
