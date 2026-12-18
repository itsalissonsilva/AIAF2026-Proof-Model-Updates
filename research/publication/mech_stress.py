"""Certify the targeted rank-one example on the frozen traces, including every vocabulary row."""
import base64
import hashlib
import math
import time

import numpy as np
import torch

from mechanism import init,emit,pack,REV,panel
from mech_cert import lift,Z
from mech_main import fingerprint
from mech_design import select,test_rows

D = 1 << 30
T = 1 << 19
G = D*D//(T*T)


def split(x):
    q = torch.round(x*D)
    hi = torch.floor(q/T)
    lo = q-hi*T
    assert max(hi.abs().max().item(),lo.abs().max().item())<=1<<21
    return hi,lo


def rankings(head,x,winners):
    # x is the product of two binary32 vectors, exactly representable in double.
    # Each dot product of limbs is an exact integer of magnitude at most 2^52.
    # Downward rounding of the last three terms costs less than three grid units.
    a,b = split(x)
    n = len(winners)
    best = torch.full((n,),-(1<<62),dtype=torch.int64,device=x.device)
    wins = torch.empty_like(best)
    offset = 0
    for block in head.split(8192):
        c,d = split(block.double())
        scores = (a@c.T).long()
        for lhs,rhs,den in ((a,d,T),(b,c,T),(b,d,T*T)):
            scores += torch.floor((lhs@rhs.T)/den).long()
        idx = torch.where((winners>=offset)&(winners<offset+len(block)))[0]
        j = winners[idx]-offset
        wins[idx] = scores[idx,j]
        scores[idx,j] = -(1<<62)
        best = torch.maximum(best,scores.max(1).values)
        offset += len(block)
    assert offset==248320 and int(winners.min())>=0 and int(winners.max())<offset
    return (wins-best).tolist()


def margin(y,h,a,b,w,eps,updated):
    # Scale residual by Z^3 throughout. Score has numerator scale Z^5.
    y = y*(Z**2)
    if updated:
        y = y+b*int(h@a)
    return [int(y@w),int(y@y)+eps*Z**4]


def main():
    import json
    from pathlib import Path
    r = json.loads(Path("results/mech_main.json").read_text(encoding="utf8"))["rows"]
    factors,expected = r["stress"]["factors"],r["base"]["digests"]
    index,unit = r["stress"]["target_index"],r["discovery"]["native"]["best"]
    start = time.monotonic()
    tok,body,head = init()
    units,details,_ = select(tok,body,head)
    assert unit==details["native"]["best"]
    rows = test_rows(tok)
    base = panel(body,head,rows)
    ab = panel(body,head,rows,units["native"])
    digests = [fingerprint(r[k]) for r in (base,ab) for k in ("h","y")]
    assert expected==digests
    gain = 1.+body.norm.weight.float()
    x = base["y"].double()*gain.double()
    caps = [math.ceil(float(t.abs().max())) for t in (head,x)]
    gaps = rankings(head,x,base["winner"])
    a,b = [lift(torch.from_numpy(np.frombuffer(base64.b64decode(s),dtype="<f4").copy())) for s in factors]
    h = lift(base["h"])
    s = (h@a).tolist()
    scaled = b*lift(gain)
    delta = int(sum(abs(y) for y in scaled))
    emit("META",dict(mode="mech_stress",rev=REV,digests=digests,index=index,grid=G,
                     caps=caps,z=Z,norm=int(a@a)*int(b@b),delta=delta,
                     factors=[hashlib.sha256(base64.b64decode(f)).hexdigest() for f in factors]))
    pack("rank",dict(winner=base["winner"].tolist(),gap=gaps,coeff=s))
    eps = body.config.rms_norm_eps*Z**2
    assert eps.is_integer()
    stats = {}
    for i in range(len(rows)):
        w = (lift(head[rows[i]["target"]])-lift(head[rows[i]["rival"]]))*lift(gain)
        vals = []
        for updated in (False,True):
            for r in (base,ab):
                vals.append(margin(lift(r["y"][i]),lift(r["h"][i]),a,b,w,int(eps)*1024,updated))
        stats[str(i)] = vals
    pack("effect",stats)
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
