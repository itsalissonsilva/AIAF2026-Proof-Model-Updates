"""Re-fit on the pinned checkpoint, then derive integer bounds for two frozen traces."""
import math
import time
from itertools import permutations

import numpy as np
import torch

from mechanism import init,panel,emit,pack,REV
from mechanism_train import train,task,ARMS,SEEDS
from mech_design import select,test_rows

Z = 1 << 80
G = 1 << 30
MICRO = 10**6


def lift(t):
    # Every input must be exactly representable on this dyadic grid.
    x = t.detach().cpu().double().numpy()
    v = np.ldexp(x,80)
    assert np.isfinite(v).all() and (v==np.trunc(v)).all()
    return np.frompyfunc(int,1,1)(v)


def up(a,b):
    assert a>=0 and b>0
    return (a+b-1)//b


def sqrt_grid(num,den,upper=True):
    assert num>=0 and den>0
    root = math.isqrt(num*G*G//den)
    return root+int(upper and root*root*den<num*G*G)


def det(m):
    n = len(m)
    total = 0
    for p in permutations(range(n)):
        sign = (-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))
        total += sign*math.prod(m[i,p[i]] for i in range(n))
    return total


def projector(factors,budget):
    a,b = map(lift,factors)
    gram = a@a.T
    assert int((gram*(b.T@b)).sum())*MICRO**2<=budget**2*Z**4
    denominator = det(gram)
    assert denominator>0
    adj = np.empty((4,4),dtype=object)
    for i in range(4):
        for j in range(4):
            adj[i,j] = (-1)**(i+j)*det(np.delete(np.delete(gram,j,0),i,1))
    assert np.array_equal(gram@adj,np.eye(4,dtype=object)*denominator)
    def radii(x):
        z = x@a.T
        norms = ((z@adj)*z).sum(1)
        return [sqrt_grid(int(v)*budget**2,denominator*Z**2*MICRO**2) for v in norms]
    return radii


def prepare(body,head,rows,base,ab):
    indices = [[r["target"] for r in rows],[r["rival"] for r in rows]]
    # The folded gain is the actual binary32 multiplier of the final Qwen RMSNorm.
    gain = lift(1.+body.norm.weight.float())
    w = (lift(head[indices[0]])-lift(head[indices[1]]))*gain
    y,z = lift(base["y"]),lift(ab["y"])
    eps = float(body.config.rms_norm_eps)
    n,d = y.shape
    assert d==1024 and (eps*Z**2).is_integer()
    eps = int(eps*Z**2)*d
    fields = []
    for i in range(n):
        a,b = int(y[i]@w[i]),int(z[i]@w[i])
        yf,ya = int(y[i]@y[i])+eps,int(z[i]@z[i])+eps
        plus,minus = y[i]+z[i],y[i]-z[i]
        fields.append(dict(sign=int(a>b)-int(a<b),gap=abs(a-b)*G//Z**3,
            abs_n=up(abs(b)*G,Z**3),wnorm=sqrt_grid(int(w[i]@w[i]),Z**4),
            lower=sqrt_grid(yf,Z**2,False),upper=sqrt_grid(yf,Z**2),
            other=sqrt_grid(ya,Z**2,False),squares=up(abs(yf-ya)*G**2,Z**2),
            plus=sqrt_grid(int(plus@plus),Z**2),minus=sqrt_grid(int(minus@minus),Z**2)))
    return fields,lift(base["h"]),lift(ab["h"])


def bound(fields,h,ha,factors,budget):
    radii = projector(factors,budget)
    # Project h and ha only once. Sum and difference are formed before rounding.
    r,t,p,m = np.array(radii(np.concatenate((h,ha,h+ha,h-ha))),dtype=object).reshape(4,-1).tolist()
    result = []
    for i,s in enumerate(fields):
        w = s["wnorm"]
        joint = up(w*m[i],G)
        separate = up(w*(r[i]+t[i]),G)
        lo = max(s["lower"]-r[i],0)
        ra = max(s["other"]-t[i],0)
        rf = s["upper"]+r[i]
        change = s["minus"]+m[i]
        if lo+ra>0:
            diff = s["squares"]+s["plus"]*m[i]+s["minus"]*p[i]+p[i]*m[i]
            change = min(change,up(diff,lo+ra))
        cap = s["abs_n"]+up(w*t[i],G)
        result.append([s["sign"],s["gap"],joint,separate,cap,change,ra,rf])
    return result


def main():
    from mech_main import fingerprint
    start = time.monotonic()
    tok,body,head = init()
    groups,labelhead = task(tok,body,head)
    units,details,delta = select(tok,body,head)
    rows = test_rows(tok)
    base = panel(body,head,rows)
    ab = panel(body,head,rows,units["native"])
    emit("META",dict(mode="mech_cert",rev=REV,grid=G,unit=details["native"]["best"],
                      digests=[fingerprint(r[k]) for r in (base,ab) for k in ("h","y")]))
    stats = prepare(body,head,rows,base,ab)
    for seed in SEEDS:
        runs = [train(body,labelhead,groups,seed,m,delta) for m in ARMS]
        budget = math.ceil(max(info["norm"] for _,info in runs)*MICRO+1)
        for factors,info in runs:
            key = f'{seed}/{info["method"]}'
            evidence = bound(*stats,factors,budget)
            emit("FIT",dict(key=key,sha256=info["sha256"],budget=budget))
            pack(key,evidence)
            print("CERT",key,sum(d>u for _,d,u,*rest in evidence),
                  sum((d-u)*ra>cap*c for _,d,u,sep,cap,c,ra,rf in evidence),flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
