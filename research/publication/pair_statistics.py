"""Lossless integer reduction of two Gated DeltaNet intervention traces for local replay."""
import math
import time

import numpy as np
from mechanism import init,panel,emit,pack,REV
from mechanism_train import train,task,ARMS,SEEDS
from mech_design import select,test_rows
from mech_main import fingerprint
from mech_cert import lift,Z,MICRO


def main():
    start=time.monotonic()
    tok,body,head=init()
    groups,labelhead=task(tok,body,head)
    units,details,delta=select(tok,body,head)
    rows=test_rows(tok)
    base=panel(body,head,rows)
    ab=panel(body,head,rows,units["native"])
    h,k=lift(base["h"]),lift(ab["h"])
    y,z=lift(base["y"]),lift(ab["y"])
    eps=body.config.rms_norm_eps*Z**2
    assert eps.is_integer() and y.shape[1]==1024
    left,right=([r[v] for r in rows] for v in ("target","rival"))
    w=(lift(head[left])-lift(head[right]))*lift(1.+body.norm.weight.float())
    emit("META",dict(mode="pair_statistics",rev=REV,grid=Z,eps=int(eps)*1024,
        unit=details["native"]["best"],digests=[fingerprint(r[t]) for r in (base,ab) for t in ("h","y")]))
    pack("readout",[[int(s@s),int(t@t),int(s@t),int(r@s),int(r@t),int(r@r)]
                     for s,t,r in zip(y,z,w)])
    for seed in SEEDS:
        runs=[train(body,labelhead,groups,seed,method,delta) for method in ARMS]
        budget=math.ceil(max(info["norm"] for _,info in runs)*MICRO+1)
        for factors,info in runs:
            name=str(seed)+"/"+info["method"]
            a,b=map(lift,factors)
            gram=a@a.T
            emit("FIT",dict(key=name,sha256=info["sha256"],budget=budget,gram=gram.tolist(),
                            outgram=(b.T@b).tolist()))
            pack(name,np.stack((h@a.T,k@a.T),axis=1).tolist())
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
