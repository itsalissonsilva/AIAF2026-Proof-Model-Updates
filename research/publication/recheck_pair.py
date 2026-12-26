"""Second verifier. Reconstruct projected Gram entries by solving linear systems.

This pass is independent of the floating search and the scalar 2x2 inverse formula.
It consumes only the dyadic capture, proposed decisions and exact proof objects.
"""
import json
import math
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import numpy as np


def sqrt_interval(x):
    assert x>=0
    g=2**96
    n=math.isqrt(int(x*g*g))
    assert n*n<=x*g*g<(n+1)**2
    return F(n,g),F(n+(n*n!=x*g*g),g)


def solve(a,b):
    n=len(a)
    arr=np.array([list(map(F,list(x)+list(y))) for x,y in zip(a,b,strict=True)],dtype=object)
    for i in range(n):
        assert arr[i,i]>0
        arr[i]=arr[i]/arr[i,i]
        for j in range(n):
            if i!=j: arr[j]=arr[j]-arr[j,i]*arr[i]
    return arr[:,n:]


def oriented(a,c,r,s):
    assert r>0 and s>0
    if a>=0 and c<=0: return int(a>0 or c<0)
    if a<=0 and c>=0: return -1
    x=a*a/r-c*c/s
    return (1 if a>0 else -1)*((x>0)-(x<0))


def check(item,extra,U,H,e,b):
    w,a,c=U[0]
    y,j,t=U[1,1],U[1,2],U[2,2]
    h,k,rho=H[0,0],H[1,1],H[0,1]
    r,s=y+e,t+e
    o=oriented(a,c,r,s)
    assert o==item["original"] and o
    grid=2**40
    q=F(math.isqrt(int((r/s)*grid*grid)),grid)
    if item["accepted"]:
        d,loss,lo,both,C,S,upper=[F(n,grid) for n in item["values"]]
        assert o*(a-q*c)>=d and loss**2>=b*b*w*(h-2*q*rho+q*q*k)
        assert C>=abs(c) and (C-abs(c))**2>=b*b*w*k
        lower0=sqrt_interval(r)[0]-sqrt_interval(b*b*h)[1]
        lower1=sqrt_interval(s)[0]-sqrt_interval(b*b*k)[1]
        assert 0<lo<=lower1 and 0<both<=max(0,lower0)+q*lower1
        assert upper>=sqrt_interval(r)[1]+sqrt_interval(b*b*h)[1]
        x=S-abs(r-q*q*s)
        u=4*b*b*(y*h+q**4*t*k-2*q*q*j*rho)
        v=b**4*((h+q*q*k)**2-4*q*q*rho*rho)
        assert min(x,u,v)>=0 and x*x>=u+v and (x*x-u-v)**2>=4*u*v
        gap=d-loss-C*S/(lo*both)
        assert gap>0 and item["strong"]==(640*gap>upper)
        return "centered"
    if item["refuted"] or "edit" in extra:
        if item["refuted"]:
            tau=-o*F(item["scale"],grid)
            D=np.array([[tau,-tau*q],[0,0],[0,0]],dtype=object)
        else:
            D=np.array(list(map(F,extra["edit"])),dtype=object).reshape(3,2)
        assert np.trace(D.T@U@D@H)<=b*b
        new=D@H+np.array([[0,0],[1,0],[0,1]],dtype=object)
        R=new.T@U@new
        f,g=U[0]@new
        assert o*oriented(f,g,R[0,0]+e,R[1,1]+e)<0
        return "counterexample"
    # Independent, tighter initial interval to check the producer's interval.
    def get_range(up):
        def rt(n,ceil=False):
            if not up: return sqrt_interval(n)[int(ceil)]
            base=math.isqrt(int(n*grid*grid))
            return F(base+int(ceil and base*base<grid*grid*n),grid)
        drift=abs(r-q*q*s)+2*b*rt(y*h+q**4*t*k-2*q*q*j*rho,True)+b*b*rt((h+q*q*k)**2-4*q*q*rho*rho,True)
        f=max(rt(e),rt(r)-b*rt(h,True))
        g=max(rt(e),rt(s)-b*rt(k,True))
        width=drift/(g*(f+q*g))
        return max(0,q-width),q+width,(rt(s,True)+b*rt(k,True))**2
    L,R,cap=get_range(True)
    low,high,hi_cap=get_range(False)
    assert L<=low<=high<=R and cap>=hi_cap
    prev=F(0)
    for edge,pars in extra["proof"]:
        end=F(edge)
        assert prev<end<=1
        lam,m0,m1=map(F,pars)
        error=max(0,-lam)*(end-prev)**2*(R-L)**2*cap/4
        for frac,m in [(prev,m0),(end,m1)]:
            z=L+frac*(R-L)
            grad=np.array([[o,-o*z],[2*lam,0],[0,-2*lam*z*z]],dtype=object)
            # Parametrize the restricted quadratic in the nonorthogonal basis
            # of the two projected inputs. Positivity follows from both pivots.
            A=m*H+lam*H@np.diag([F(1),-z*z])@H
            assert m>0 and A[0,1]==A[1,0]
            B=H@grad.T
            correction=np.trace(U@B.T@solve(A,B))/4
            assert o*(a-z*c)+lam*(r-z*z*s)>m*b*b+correction+error
        prev=end
    assert prev==1
    return "quadratic"


def main():
    def load(k): return json.loads(Path("results/pair_"+k+".json").read_bytes())
    raw=load("statistics")
    items=load("decisions")["rows"]
    extras=load("proofs")
    g=raw["meta"]["grid"]
    counts=Counter()
    for idx,fit in enumerate(raw["fits"]):
        key=fit["key"]
        a=fit["gram"]
        b=F(fit["budget"],10**6)
        assert sum(x*y for r,s in zip(a,fit["outgram"]) for x,y in zip(r,s))<=b*b*g**4
        data=raw["rows"][key]
        # Solve all projection systems for one adapter together.
        rhs=np.array(data,dtype=object).reshape(-1,4).T
        solution=solve(a,rhs)
        for i,(y,t,yt,n,p,w) in enumerate(raw["rows"]["readout"]):
            H=rhs[:,2*i:2*i+2].T@solution[:,2*i:2*i+2]/(g*g)
            U=np.array([[F(w,g**4),F(n,g**3),F(p,g**3)],[F(n,g**3),F(y,g*g),F(yt,g*g)],
                        [F(p,g**3),F(yt,g*g),F(t,g*g)]],dtype=object)
            r=items[idx*256+i]
            assert r["id"]==key+"/"+str(i)
            counts[check(r,extras.get(r["id"],{}),U,H,F(raw["meta"]["eps"],g*g),b)]+=1
    assert sum(counts.values())==len(items)==3840
    print(counts)


if __name__=="__main__":
    assert __debug__
    main()
