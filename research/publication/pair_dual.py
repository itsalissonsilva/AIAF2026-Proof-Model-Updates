"""Resolve ambiguous paired signs with exact counterexamples or quadratic lower bounds.

Only the proposal construction uses floating point. Every decision is replayed over
fractions from the same dyadic dot products, including both ends of each interval.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np
from pair_decisions import order, root, dot, inverse
from mech_records import save


def cases(data):
    z=data["meta"]["grid"]
    eps=F(data["meta"]["eps"],z**2)
    for fit in data["fits"]:
        inv=inverse(fit["gram"])
        b=F(fit["budget"],10**6)
        key=fit["key"]
        for i,((h,k),(y,t,yt,a,c,w)) in enumerate(zip(data["rows"][key],data["rows"]["readout"],strict=True)):
            hh,hk,kk=[dot(v,inv,u)/z**2 for v,u in [(h,h),(h,k),(k,k)]]
            y,t,yt=F(y,z**2),F(t,z**2),F(yt,z**2)
            a,c,w=F(a,z**3),F(c,z**3),F(w,z**4)
            assert hh*kk>hk*hk and y*t>=yt*yt
            yield f"{key}/{i}", (y+eps,t+eps,y,t,yt,a,c,w,hh,kk,hk,b,order(a,c,y+eps,t+eps))


def form(p,q,lam,mu):
    """Lower bound on oriented numerator plus lam times the equality constraint."""
    r,s,y,t,yt,a,c,w,h,k,j,b,o=p
    tr=h-q*q*k
    det=mu*mu+mu*lam*tr-lam*lam*q*q*(h*k-j*j)
    if mu<=0 or det<=0 or 2*mu+lam*tr<=0:
        return None
    # H transpose (mu I + lam Q) inverse H by the two by two inverse formula.
    de=h*k-j*j
    hh=(mu*h-lam*q*q*de)/det
    kk=(mu*k+lam*de)/det
    hk=mu*j/det
    aa=w+4*lam*(o*a+lam*y)
    cc=w+4*lam*q*(o*c+lam*q*t)
    ac=w+2*lam*o*(a+q*c)+4*lam*lam*q*yt
    penalty=(aa*hh+q*q*cc*kk-2*q*ac*hk)/4
    return o*(a-q*c)+lam*(r-q*q*s)-mu*b*b-penalty


def bounds(p):
    r,s,y,t,yt,a,c,w,h,k,j,b,o=p
    q=root(r/s)
    loss=abs(r-q*q*s)+2*b*root(y*h+q**4*t*k-2*q*q*yt*j,True)
    loss+=b*b*root((h+q*q*k)**2-4*q*q*j*j,True)
    lo=max(root(s-t),root(s)-b*root(k,True))
    bot=max(root(r-y),root(r)-b*root(h,True))+q*lo
    radius=loss/(bot*lo)
    return max(F(0),q-radius),q+radius,(root(s,True)+b*root(k,True))**2


def block(p,l,u,cap,params):
    lam,mu0,mu1=map(F,params)
    # Subtract the chord error of a convex quadratic on [l,u].
    pen=max(0,-lam)*(u-l)**2*cap/4
    for q,mu in [(l,mu0),(u,mu1)]:
        val=form(p,q,lam,mu)
        if val is None or val<=pen:
            return False
    return True


def opponent(p,coeff):
    r,s,y,t,yt,a,c,w,h,k,j,b,o=p
    # M = [w y t] D [h k]^T, where every coefficient of D is rational.
    d=np.asarray([F(v) for v in coeff],dtype=object).reshape(3,2)
    U=np.array([[w,a,c],[a,y,yt],[c,yt,t]],dtype=object)
    H=np.array([[h,j],[j,k]],dtype=object)
    shifts=d@H
    if (d*(U@shifts)).sum()>b*b:
        return False
    v=U@shifts
    nr=r+2*v[1,0]+sum(v[:,0]*shifts[:,0])
    ns=s+2*v[2,1]+sum(v[:,1]*shifts[:,1])
    return o*order(a+v[0,0],c+v[0,1],nr,ns)<=0


def verify(p,answer):
    if "edit" in answer:
        return opponent(p,answer["edit"])
    l,u,cap=bounds(p)
    last=F(0)
    if not answer.get("proof"):
        return False
    for end,params in answer["proof"]:
        nxt=F(end)
        if not last<nxt<=1 or not block(p,l+(u-l)*last,l+(u-l)*nxt,cap,params):
            return False
        last=nxt
    return last==1


def proposals(p):
    r,s,y,t,yt,a,c,w,h,k,j,b,o=map(float,p)
    H=np.array([[h,j],[j,k]])
    U=np.array([[w,a,c],[a,y,yt],[c,yt,t]])
    def norm(d):
        return np.sqrt(max(0.,np.sum(d*(U@d@H))))
    def values(d):
        shift=d@H
        v=U@shift
        nr=r+2*v[1,0]+v[:,0]@shift[:,0]
        ns=s+2*v[2,1]+v[:,1]@shift[:,1]
        return np.sqrt(nr/ns),a+v[0,0],c+v[0,1],nr,ns
    d=np.zeros((3,2))
    # Fixed-point iterations on the negative gradient of the signed gap.
    for _ in range(40):
        q,_,c1,nr,ns=values(d)
        lam=-o*c1/(2*q*ns)
        grad=np.array([[o,-o*q],[2*lam,0],[0,-2*lam*q*q]])+2*lam*(d@H)*np.array([1,-q*q])
        if norm(grad)==0: break
        nxt=-b*grad/norm(grad)
        change=norm(nxt-d)
        d=nxt
        q,a1,c1,nr,ns=values(d)
        if o*(a1-q*c1)<0:
            for shrink in (1e-10,1e-13,1e-15):
                edit=[str(F(float(x*(1-shrink)))) for x in d.flat]
                if opponent(p,edit):
                    return {"edit":edit}
        if change<1e-10*b: break
    lo,hi,cap=bounds(p)
    def mu(q,lam):
        tr=h-q*q*k
        floor=max(0.,(-lam*tr+abs(lam)*np.sqrt(tr*tr+4*q*q*(h*k-j*j)))/2)
        g=np.array([[o,-o*q],[2*lam,0],[0,-2*lam*q*q]])
        z=lam*(H*np.array([1,-q*q]))
        def norm2(m):
            m00,m01,m10,m11=z.flat
            inv=np.array([[m+m11,-m01],[-m10,m+m00]])/((m+m11)*(m+m00)-m01*m10)
            return norm(g@inv)/2
        l=floor
        u=floor+norm(g)/(2*b)+1e-13
        for _ in range(30):
            m=(l+u)/2
            if norm2(m)>b:
                l=m
            else:
                u=m
        return str(F(float(u)))
    proof=[]
    def split(x1,x2,depth):
        l,u=lo+(hi-lo)*x1,lo+(hi-lo)*x2
        mid=float(l+u)/2
        # A multiplier adapted to this interval or to the candidate boundary.
        for v in (lam,-o*c/(2*mid*s)):
            params=[str(F(float(v))),mu(float(l),v),mu(float(u),v)]
            if block(p,l,u,cap,params):
                proof.append([str(x2),params])
                return True
        if depth==0: return False
        m=(x1+x2)/2
        return split(x1,m,depth-1) and split(m,x2,depth-1)
    if split(F(0),F(1),6):
        return {"proof":proof}
    return {}


def main(search):
    rootdir=Path("results")
    data,dec=[json.loads((rootdir/(k+".json")).read_bytes()) for k in ("pair_statistics","pair_decisions")]
    path=rootdir/"pair_dual.json"
    answers={} if search else json.loads((rootdir/"pair_proofs.json").read_bytes())
    count=dict(proof=0,edit=0,open=0)
    ids=[]
    for (key,p),row in zip(cases(data),dec["rows"],strict=True):
        assert row["id"]==key and row["original"]==p[-1]
        if row["accepted"] or row["old"] or row["refuted"]:
            continue
        ids.append(key)
        if search and not answers.get(key):
            answers[key]=proposals(p)
            print(key,next(iter(answers[key]),"unresolved"),flush=True)
        ans=answers[key]
        if ans:
            assert len(ans)==1 and verify(p,ans)
        count[next(iter(ans),"open")]+=1
        if len(ids)%50==0:
            print(len(ids),count,flush=True)
    assert len(set(ids))==len(ids)==dec["summary"]["total"]["open"] and set(ids)==answers.keys()
    print(count)
    if search: save(path,answers)


if __name__=="__main__":
    import sys
    assert __debug__
    main("--search" in sys.argv)
