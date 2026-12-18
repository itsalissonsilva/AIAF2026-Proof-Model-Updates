"""Held-out retrieval and paired final-layer adaptation."""
import base64
import hashlib
import time

import numpy as np
import torch
import transformers
from mechanism import init,panel,emit,pack,REV,lowrank,DEVICE
from mechanism_train import task,train,SEEDS,ARMS
from mech_design import fields,pair_measures,select,test_rows


def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def trace(body,head,rows,base,ab,factors):
    def predict(data):
        y = data["y"]+lowrank(data["h"],factors)
        logits = body.norm(y)@head.T
        i = torch.arange(len(rows),device=DEVICE)
        m = logits[i,[r["target"] for r in rows]]-logits[i,[r["rival"] for r in rows]]
        top = logits.topk(2,dim=1)
        return m,top.indices[:,0],top.values[:,0]-top.values[:,1]
    m,w,g = predict(base)
    n,wa,_ = predict(ab)
    return dict(margin=m.tolist(),ablated=n.tolist(),winner=w.tolist(),gap=g.tolist(),
                removed_winner=wa.tolist(),numerator=pair_measures(body,head,rows,base,ab,factors)["numerator"])


def replay(body,head,rows,unit,factors,ix):
    sample = [rows[k] for k in ix]
    ref = panel(body,head,sample,check=True)
    minus = panel(body,head,sample,unit,check=True)
    new = panel(body,head,sample,update=factors,check=True)
    other = panel(body,head,sample,unit,update=factors,check=True)
    return dict(indices=ix,ref=fields(ref),minus=fields(minus),new=fields(new),other=fields(other))


def examples(rows,base,ab,result):
    e = (base["margin"]-ab["margin"]).cpu().numpy()
    f = np.subtract(result["margin"],result["ablated"])
    ok = (np.array(result["winner"])==base["winner"].tolist()) & (np.array(result["winner"])==[r["target"] for r in rows])
    score = np.where(e*f<0,np.minimum(abs(e),abs(f)),0)
    order = sorted(np.flatnonzero(ok).tolist(),key=lambda j:(score[j],abs(e[j]-f[j])),reverse=True)
    return order[:3]


def stress(body,head,rows,unit,base,ab,budget):
    # A single downstream rank-one update. Its input direction lies in the
    # orthogonal complement of all intact final-projection inputs.
    x = base["h"].double()
    a = ab["h"].double()
    _,s,v = torch.linalg.svd(x,full_matrices=False)
    assert s[-1]>1e-10*s[0]
    residual = a-(a@v.T)@v
    distance = residual.norm(dim=1)
    ids = torch.tensor([[r["target"],r["rival"]] for r in rows],device=DEVICE)
    w = (head[ids[:,0]].double()-head[ids[:,1]].double())*(1.+body.norm.weight.float()).double()
    e = base["margin"]-ab["margin"]
    eligible = (base["winner"]==ids[:,0])&(e.abs()>=.05)&(base["gap"]>.1)
    assert eligible.any()
    gain = w.norm(dim=1)*distance/(ab["y"].double().square().mean(1)+body.config.rms_norm_eps).sqrt()
    ratio = gain/(e.abs()+.1)
    j = int(ratio.masked_fill(~eligible,-1.).argmax())
    scale = min(.999*budget,float((2*abs(e[j])+.2)/gain[j]))
    direction = residual[j]/distance[j]
    change = e[j].sign()*w[j]/w[j].norm()*scale
    factors = (direction[None].float(),change[:,None].float())
    result = trace(body,head,rows,base,ab,factors)
    check = replay(body,head,rows,unit,factors,[j])
    out = dict(target_index=j,norm=scale,budget=budget,read_distance=float(distance[j]),
               max_intact_shift=float(lowrank(x.float(),factors).norm(dim=1).max()),
               factors=[base64.b64encode(t.cpu().numpy().tobytes()).decode() for t in factors],
               response=result,check=check)
    return out


def main():
    start = time.monotonic()
    tok,body,head = init()
    groups,labelhead = task(tok,body,head)
    emit("META",dict(mode="mech_main",rev=REV,torch=torch.__version__,transformers=transformers.__version__,
                     gpu=torch.cuda.get_device_name(),seeds=SEEDS,arms=ARMS))
    test = groups["test"]
    pack("task",dict(keys={k:g["keys"] for k,g in groups.items()},labels=test["target"].tolist(),
                   original=(body.norm(test["y"])@labelhead.T).argmax(1).tolist()))
    units,details,delta = select(tok,body,head)
    pack("discovery",details)
    print("SELECT",details["native"]["best"],flush=True)
    rows = test_rows(tok)
    pack("prompts",rows)
    base = panel(body,head,rows,check=True)
    for name,unit in units.items():
        other = panel(body,head,rows,unit)
        if name=="native":
            ab = other
        pack(name,fields(other))
        print("EFFECT",name,float((base["margin"]-other["margin"]).abs().mean()),flush=True)
    ref = pair_measures(body,head,rows,base,ab)
    pack("base",dict(**fields(base),exact_input=ref,
            digests=[fingerprint(r[k]) for r in (base,ab) for k in ("h","y")]))
    print("BASE",sum(w==r["target"] for w,r in zip(base["winner"].tolist(),rows)),base["errors"],flush=True)
    budgets = []
    for seed in SEEDS:
        fits = {}
        for method in ARMS:
            factors,info = train(body,labelhead,groups,seed,method,delta)
            fits[method] = (factors,info)
            emit("FIT",info)
        budget = np.ceil(max(item[1]["norm"] for item in fits.values())*1e6+1)/1e6
        budgets.append(budget)
        for method,(factors,info) in fits.items():
            result = trace(body,head,rows,base,ab,factors)
            ix = examples(rows,base,ab,result)
            check = replay(body,head,rows,units["native"],factors,ix) if ix else None
            pack(f"{seed}/{method}",dict(**result,budget=budget,check=check))
            e = np.subtract(base["margin"].tolist(),ab["margin"].tolist())
            f = np.subtract(result["margin"],result["ablated"])
            stable = np.array(result["winner"])==base["winner"].tolist()
            print("CHANGE",seed,method,int(stable.sum()),int((stable&(e*f<0)&(abs(e)>=.05)&(abs(f)>=.05)).sum()),
                  int((stable&(abs(e-f)>=.1)).sum()),flush=True)
    demo = stress(body,head,rows,units["native"],base,ab,float(np.median(budgets)))
    pack("stress",demo)
    print("STRESS",demo["target_index"],demo["norm"],demo["max_intact_shift"],flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
