"""Fit final down-projection adapters on a separate sentiment task."""
import hashlib
import io

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from torch.nn import functional as F

from mechanism import DEVICE,tid,lowrank

SST_REV = "8a5c65785cdc5a2668e3dc7369986b0a4d50b5c5"
SEEDS = (3793,3881,4001,4099,4211)
ARMS = ("plain","paired","random")
STEPS = (2,4,8,12,16,20,24,32)
SCALES = (.25,.5,.75,1.)


def task(tok,body,head,return_tokens=False):
    rng = np.random.default_rng(55272)
    seen = set()
    sets = {s:[] for s in ("train","dev","test")}
    for split,parts in (("validation",[("test",96),("dev",80)]),("train",[("train",64)])):
        url = f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REV}/default/sst2-{split}.parquet"
        response = requests.get(url,timeout=90)
        response.raise_for_status()
        frame = pq.read_table(io.BytesIO(response.content)).to_pydict()
        for label in range(2):
            indices = iter(rng.permutation(np.flatnonzero(np.asarray(frame["label"])==label)))
            for section,count in parts:
                while count:
                    i = int(next(indices))
                    text = " ".join(frame["sentence"][i].split())
                    ids = tok.encode("Classify the sentiment of this movie review. Answer using the label code A or B.\nReview: "
                                     +text+"\nLabel:",add_special_tokens=False)
                    if len(ids)>80 or text.casefold() in seen:
                        continue
                    seen.add(text.casefold())
                    sets[section].append((ids,label,f"{split}/{i}"))
                    count -= 1
    labelhead = head[[tid(tok," B"),tid(tok," A")]]
    if return_tokens:
        return sets,labelhead
    groups = {}
    with torch.no_grad():
        for section,rows in sets.items():
            features = []
            residuals = []
            for offset in range(0,len(rows),24):
                sample = rows[offset:offset+24]
                length = max(len(r[0]) for r in sample)
                tokens = torch.tensor([r[0]+[0]*(length-len(r[0])) for r in sample],device=DEVICE)
                pos = torch.tensor([len(r[0])-1 for r in sample],device=DEVICE)
                idx = torch.arange(len(sample),device=DEVICE)
                def record(target):
                    def hook(_,x,y):
                        target.append(x[0][idx,pos])
                    return hook
                first = body.layers[-1].mlp.down_proj.register_forward_hook(record(features))
                last = body.norm.register_forward_hook(record(residuals))
                try:
                    body(input_ids=tokens,use_cache=False)
                finally:
                    first.remove()
                    last.remove()
            groups[section] = dict(h=torch.cat(features),y=torch.cat(residuals),
                target=torch.tensor([r[1] for r in rows],device=DEVICE),keys=[r[2] for r in rows])
    return groups,labelhead


def projection(delta,method,seed):
    if method=="plain":
        return None
    if method=="paired":
        features = F.normalize(delta.double(),dim=1)
        _,s,v = torch.linalg.svd(features,full_matrices=False)
        assert s[15]>s[0]*1e-7
        return v[:16].float().contiguous()
    gen = torch.Generator().manual_seed(seed+8011)
    x = torch.randn(delta.shape[1],16,dtype=torch.float64,generator=gen)
    return torch.linalg.qr(x).Q.T.float().to(DEVICE)


def train(body,head,groups,seed,method,delta):
    trainset,dev,test = (groups[k] for k in ("train","dev","test"))
    gen = torch.Generator().manual_seed(seed)
    q = projection(delta,method,seed)
    a = torch.nn.Parameter((torch.randn(4,trainset["h"].shape[1],generator=gen)*.02).to(DEVICE))
    b = torch.nn.Parameter(torch.zeros(trainset["y"].shape[1],4,device=DEVICE))
    def project():
        if q is not None:
            with torch.no_grad():
                a.sub_((a@q.T)@q)
    project()
    opt = torch.optim.AdamW([a,b],lr=.006,weight_decay=0.)
    grid = []
    best = None
    for step in range(1,STEPS[-1]+1):
        i = torch.randperm(len(trainset["target"]),generator=gen)[:16].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        logits = body.norm(trainset["y"][i]+lowrank(trainset["h"][i],(a,b)))@head.T
        F.cross_entropy(logits,trainset["target"][i]).backward()
        opt.step()
        project()
        if step in STEPS:
            with torch.no_grad():
                change = lowrank(dev["h"],(a,b))
                for s in SCALES:
                    pred = body.norm(dev["y"]+s*change)@head.T
                    n = int((pred.argmax(1)==dev["target"]).sum())
                    loss = float(F.cross_entropy(pred,dev["target"]))
                    grid.append([step,s,n,loss])
                    key = abs(n-128),loss
                    if best is None or key<best[0]:
                        best = key,grid[-1],(a.clone(),b*s)
    _,choice,factors = best
    with torch.no_grad():
        def predict(f):
            return (body.norm(test["y"]+lowrank(test["h"],f))@head.T).argmax(1).tolist()
        a0,b0 = (t.double() for t in factors)
        norm = float(((a0@a0.T)*(b0.T@b0)).sum().sqrt())
        digest = hashlib.sha256(b"".join(t.cpu().numpy().tobytes() for t in factors)).hexdigest()
        return factors,dict(seed=seed,method=method,choice=choice,grid=grid,test=predict(factors),
                            equal=predict((a,b)),norm=norm,sha256=digest)
