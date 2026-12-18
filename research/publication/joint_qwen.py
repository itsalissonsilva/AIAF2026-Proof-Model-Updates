"""Evaluate the two-site update family on natural next-token decisions."""
import base64
import hashlib
import json
import time
import zlib

import numpy as np
import torch

from cloud_qwen import REV
from depth_screen import full_check
from qwen_followup import emit
from qwen_bounds import effects, reference_rows
from two_sites import SEEDS, SOURCES, capture, completions, initialize, train, suffix

DEPTH = 3


def packed(key, row):
    # Small records keep each log frame below container transport limits.
    raw = json.dumps(row, separators=(",",":"), allow_nan=False).encode()
    data = base64.b64encode(zlib.compress(raw, 6)).decode()
    digest = hashlib.sha256(raw).hexdigest()
    for start in range(0,len(data),10000):
        emit("PACK", [key,digest,start,len(data),data[start:start+10000]])


def point_evaluation(model, group, factors, u, refs):
    idx = torch.arange(len(group["keys"]), device="cuda")
    observed = []
    errors = []
    for first,second in ((0.,0.), (0.,1.), (.5,0.), (.5,1.), (1.,0.), (1.,1.)):
        predictions = []
        for subset in idx.split(32):
            value,_ = suffix(model, group, subset, factors, first,second)
            if first==second==0.:
                errors.append(float((value - group["y"][subset]).abs().max()))
            predictions.append((value.double() @ u.T).argmax(1))
        observed.append(torch.cat(predictions))
    return torch.stack(observed,1), max(errors)


def enclose(model, group, refs, factors, budget, degree, depth):
    """Refine each scale interval independently for the three sufficient tests."""
    n = len(group["keys"])
    device = group["y"].device
    smallest = torch.full((n,3),float("inf"),device=device,dtype=torch.double)
    counts = torch.zeros((n,3),device=device,dtype=torch.long)
    failed = torch.zeros((n,3),device=device,dtype=torch.bool)
    idx = torch.arange(n,device=device)
    stack = [(idx, ~failed, 0, 0)]
    evidence = []
    while stack:
        active, needed, level, node = stack.pop()
        needed = needed & ~failed[active]
        keep = needed.any(1)
        active,needed = active[keep],needed[keep]
        if not len(active):
            continue
        values = torch.cat([effects(model.model.layers[-1],group,refs,part,factors,budget,
                                    node/(2**level),(node+1)/(2**level),degree) for part in active.split(32)])
        ok = (values>1e-8) & torch.isfinite(values)
        if level == 0:
            single = ok
        accepted = needed & ok
        smallest[active] = torch.where(accepted,torch.minimum(smallest[active],values),smallest[active])
        counts[active] += accepted.long()
        if degree == 3:
            evidence.append((level,node,active,accepted,values))
        unresolved = needed & ~ok
        if level == depth:
            failed[active] |= unresolved
        else:
            for child in (2*node+1,2*node):
                stack.append((active,unresolved,level+1,child))
    floors = torch.where(failed,0.,smallest)
    if not torch.isfinite(floors).all() or ((floors[:,1] > 0) & (floors[:,0] <= 0)).any():
        raise ValueError("Invalid enclosure hierarchy")
    # A positive leaf must cover its entire dyadic subinterval. Store the rounded-down
    # lower bound on a common grid, and retain both successful joint properties.
    leaves = [[] for _ in range(n)]
    for level,node,active,accepted,values in evidence:
        selected = accepted[:,:2] & ~failed[active,:2]
        parts = torch.where(selected,values[:,:2],0.)
        quantized = (parts * (1<<30)).floor().long()
        for i,(rect,wide) in zip(active.tolist(),quantized.tolist(),strict=True):
            if rect or wide:
                leaves[i].append([level,node,rect,wide])
    return dict(single=single.tolist(),positive=(~failed).tolist(),minimum=floors.tolist(),
                counts=counts.tolist(),leaves=leaves)


@torch.no_grad()
def evaluate(model, group, refs, factors, budget, u, pilot):
    start = time.monotonic()
    observed,base_error = point_evaluation(model,group,factors,u,refs)
    winner = refs["winner"]
    preserved = (observed == winner[:,None]).all(1)
    record = dict(probes=observed.tolist(),base_error=base_error)
    for degree in (1,3):
        t0 = time.monotonic()
        result = enclose(model,group,refs,factors,budget,degree,DEPTH)
        result["elapsed"] = time.monotonic()-t0
        positive = torch.tensor(result["positive"],device="cuda")
        result["float_conflicts"] = int((positive[:,0] & ~preserved).sum())
        record[str(degree)] = result
    record["elapsed"] = time.monotonic()-start
    return record


def main(mode):
    start = time.monotonic()
    if mode not in ("joint_pilot","joint_main","joint_news","joint_topics"):
        raise ValueError(mode)
    pilot = mode == "joint_pilot"
    topics = mode == "joint_topics"
    news = mode == "joint_news" or topics
    model,tok,root,groups,head,basis = initialize()
    seeds = SEEDS[:1] if pilot else SEEDS
    methods = ("plain","template")
    if news:
        from news_task import articles, random_basis, NEWS_SEEDS, TOPIC_SEEDS
        del groups, head
        groups,head = articles(model,tok,root,capture,topics)
        seeds = TOPIC_SEEDS if topics else NEWS_SEEDS
        methods += ("random",)
        packed("articles",{name:group["keys"] for name,group in groups.items()})
    u = model.lm_head.weight.double()*model.model.norm.weight.double()
    test = groups["test"]
    emit("META",dict(mode=mode,rev=REV,seeds=seeds,depth=DEPTH,torch=torch.__version__,
                     vocab=len(u),target=test["labels"].tolist(),
                     original=(model.model.norm(test["y"])@head.T).argmax(1).tolist()))
    fitted = {}
    for seed in seeds:
        fitted[seed] = {}
        for method in methods:
            protect = random_basis(basis,seed) if method=="random" else basis
            if topics:
                pair,info = train(model,groups,head,protect,seed,method,128,(2,4,8,12,16,20,24,32,48,64))
            else:
                pair,info = train(model,groups,head,protect,seed,method,120 if news else 128)
            emit("FIT",info)
            fitted[seed][method] = pair,info["norms"][1]
    del groups, test, basis
    torch.cuda.empty_cache()
    for source in SOURCES:
        rows = (completions(tok,root,source,count=384)[256:] if news
                else completions(tok,root,source,pilot))
        if topics:
            from joint_replay import full,search
            rows = completions(tok,root,source,count=512)[384:]
            ids = torch.tensor([r[3] for r in rows],device="cuda")
            u2 = u.square().sum(1)
        group = capture(model,tok,rows)
        refs = reference_rows(u,group)
        packed(source,dict(keys=group["keys"],targets=group["labels"].tolist(),winner=refs["winner"].tolist(),
                          clearance=refs["margins"][:,0].tolist(),gap=refs["gap"].tolist(),
                          tail=refs["tail"].tolist()))
        for seed in seeds:
            budget = max(f[1] for f in fitted[seed].values())*(1+1e-9)
            for method,(factors,_) in fitted[seed].items():
                check = full_check(model,rows[:8],factors,capture(model,tok,rows[:8]))
                result = evaluate(model,group,refs,factors,budget,u,pilot)
                result.update(method=method,seed=seed,source=source,full_check=check,budget=budget)
                if topics:
                    result["replay"] = dict(full=full(model,ids,factors).tolist(),
                        probes=search(model,group,factors,u,u2,budget,refs["winner"]),budget=budget)
                key = f"{source}/{seed}/{method}"
                packed(key,result)
                print("COVERAGE",key, [np.sum(result[str(d)]["positive"],0).tolist() for d in (1,3)],
                      result["3"]["float_conflicts"],round(result["elapsed"],2), flush=True)
        del group, refs
    emit("DONE", dict(elapsed=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
                        peak=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
