"""Targeted recentered Taylor enclosures and denser direct probes."""
from pathlib import Path
import json
import time

import torch
from cloud_qwen import REV
from joint_qwen import packed
from qwen_bounds import effects, reference_rows
from qwen_followup import emit
from two_sites import initialize, train, capture, completions, suffix, SOURCES, SEEDS

GRID = 128


@torch.no_grad()
def dense(model,u,g,factors,refs,budget):
    idx = torch.arange(len(g["keys"]),device=u.device)
    V = torch.linalg.qr(factors[1][0].double().T,mode="reduced").Q
    keep = []
    wide = []
    # suffix uses a shared scalar in the two training runs. A per-example
    # tensor here broadcasts over all positions for the first update.
    values = torch.arange(GRID+1,device=u.device).float()/GRID
    replica = idx.repeat_interleave(len(values))
    ts = values.repeat(len(idx))
    u2 = u.square().sum(1)
    for i,t in zip(replica.split(32),ts.split(32),strict=True):
        y,h = suffix(model,g,i,factors,t[:,None,None],0.)
        w = refs["winner"][i]
        a,b = factors[1]
        updated = y+(h@a.T)@b.T
        dots = y.double()@u.T
        other = updated.double()@u.T
        keep.append(torch.stack((dots.argmax(1),other.argmax(1)),1))
        gaps = dots.gather(1,w[:,None])-dots
        distance = (u2[w,None]+u2[None,:]-2*(u[w]@u.T)).clamp_min(1e-30).sqrt()
        limits = gaps/distance
        limits.scatter_(1,w[:,None],float("inf"))
        rival = limits.argmin(1)
        unit = torch.nn.functional.normalize(u[w]-u[rival],dim=1)
        direction = torch.nn.functional.normalize(h.double()@V,dim=1)@V.T
        assert torch.all(direction.norm(dim=1)*unit.norm(dim=1)<1.000001)
        change = -(.99999*budget)*unit*(direction*h.double()).sum(1,keepdim=True)
        adverse = (unit*(y.double()+change)).sum(1)
        wide.append(torch.stack((rival.double(),adverse),1))
    winners = torch.cat(keep).reshape(len(idx),GRID+1,2)
    rivals = torch.cat(wide).reshape(len(idx),GRID+1,2)
    return winners,rivals


@torch.no_grad()
def refine(model,g,refs,factors,budget,needed):
    n = len(g["keys"])
    idx = torch.arange(n,device=needed.device)
    stack = [(idx,needed,0,GRID)]
    bad = torch.zeros_like(needed)
    records = [[] for _ in range(n)]
    evaluations = 0
    while stack:
        active,required,lo,hi = stack.pop()
        required = required & ~bad[active]
        useful = required.any(1)
        active,required = active[useful],required[useful]
        if not len(active):
            continue
        evaluations += len(active)
        result = torch.cat([effects(model.model.layers[-1],g,refs,i,factors,budget,lo/GRID,hi/GRID,3)
                            for i in active.split(24)])[:,:2]
        good = torch.isfinite(result)&(result>1e-8)
        floors = (torch.where(good&required,result,0.)*(1<<30)).floor().long()
        for k,(a,b) in zip(active.tolist(),floors.tolist(),strict=True):
            if a or b:
                records[k].append([lo,hi,a,b])
        unresolved = required & ~good
        if hi-lo==1:
            bad[active] |= unresolved
        else:
            mid = (lo+hi)//2
            stack.extend([(active,unresolved,mid,hi),(active,unresolved,lo,mid)])
    return (needed&~bad).tolist(),records,evaluations


def main():
    start = time.monotonic()
    plan = json.loads(Path("pending.json").read_text())
    model,tok,root,groups,head,basis = initialize()
    u = model.lm_head.weight.double()*model.model.norm.weight.double()
    emit("META",dict(rev=REV,grid=GRID,mode="joint_refine",torch=torch.__version__))
    fits = {}
    for seed in SEEDS:
        for arm in ("plain","template"):
            factors,info = train(model,groups,head,basis,seed,arm)
            fits[f"{seed}/{arm}"] = (factors,info)
            emit("FIT",dict(seed=seed,method=arm,sha256=info["sha256"]))
    del groups,basis
    torch.cuda.empty_cache()
    for src in SOURCES:
        allrows = completions(tok,root,src)
        captured = capture(model,tok,allrows)
        for fit,(factors,info) in fits.items():
            entries = {k:v for k,v in plan.items() if k.startswith(src+"/"+fit+"/")}
            if not entries:
                continue
            ids = [int(k.split("/")[-1]) for k in entries]
            spec = list(entries.values())
            budget = spec[0]["budget"]
            assert all(a["digest"]==info["sha256"] and a["budget"]==budget for a in spec)
            g = {k:captured[k][ids] for k in ("x","h","y","last")}
            g.update(keys=[captured["keys"][k] for k in ids],rope=captured["rope"])
            assert g["keys"]==[a["key"] for a in spec]
            refs = reference_rows(u,g)
            assert refs["winner"].tolist()==[a["winner"] for a in spec]
            refs.update(u=u,recenter=g["y"])
            needed = torch.tensor([a["needed"] for a in spec],device=u.device)
            winners,rivals = dense(model,u,g,factors,refs,budget)
            ok,pieces,evals = refine(model,g,refs,factors,budget,needed)
            print("COVERAGE",src,fit,len(ids),evals,flush=True)
            for j,key in enumerate(entries):
                packed(key,dict(positive=ok[j],leaves=pieces[j],winners=winners[j].tolist(),
                                rivals=rivals[j].tolist() if spec[j]["needed"][1] else []))
        del captured
    emit("DONE",dict(elapsed=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
                     peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
