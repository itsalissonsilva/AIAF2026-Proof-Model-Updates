"""Re-fit by seed, replay complete models and seek explicit wide-family violations."""
import hashlib
import json
import time
import torch

from cloud_qwen import REV
from joint_qwen import packed
from news_task import articles, random_basis, NEWS_SEEDS
from qwen_followup import emit
from two_sites import initialize, capture, completions, suffix, train, update, SOURCES, SEEDS


@torch.no_grad()
def full(model,ids,factors):
    handles = []
    for module,pair in zip(model.model.layers[-2:],factors,strict=True):
        handles.append(module.mlp.down_proj.register_forward_hook(
            lambda _m,inputs,out,pair=pair:out+update(inputs[0],pair)))
    try:
        return torch.cat([model(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(1)
                          for x in ids.split(12)])
    finally:
        for hook in handles:
            hook.remove()


@torch.no_grad()
def search(model,group,factors,u,u2,budget,winner):
    """At t in {0,1/2,1}, construct an adverse last matrix with norm strictly below b."""
    idx = torch.arange(len(winner),device=u.device)
    scores = []
    # QR constructs a competitor independently of the enclosure's Gram factorization.
    V = torch.linalg.qr(factors[1][0].double().T,mode="reduced").Q
    for t in (0.,.5,1.):
        records = []
        for i in idx.split(32):
            y,h = suffix(model,group,i,factors,t,0.)
            y,h = y.double(),h.double()
            a = winner[i]
            dots = y@u.T
            gaps = dots.gather(1,a[:,None])-dots
            length = (u2[a,None]+u2[None,:]-2*(u[a]@u.T)).clamp_min(1e-30).sqrt()
            distance = gaps/length
            distance.scatter_(1,a[:,None],float("inf"))
            rival = distance.argmin(1)
            v = u[a]-u[rival]
            unit = torch.nn.functional.normalize(v,dim=1)
            projected = h@V
            direction = torch.nn.functional.normalize(projected,dim=1)@V.T
            # M = -0.99999*b*unit*direction^T, a rank-one map in the learned row space.
            change = -(.99999*budget)*unit*(direction*h).sum(1,keepdim=True)
            clean = (unit*y).sum(1)
            adverse = (unit*(y+change)).sum(1)
            assert torch.all(direction.norm(dim=1)*unit.norm(dim=1)<1.000001)
            records.append(torch.stack([rival.double(),clean,projected.norm(dim=1),adverse],dim=1))
        scores.append(torch.cat(records))
    return torch.stack(scores,1).tolist()


def experiment(news):
    model,tok,root,groups,head,basis = initialize()
    methods = ("plain","template")
    seeds = SEEDS
    name = "joint_news" if news else "joint_main"
    if news:
        del groups,head
        groups,head = articles(model,tok,root,capture)
        methods += ("random",)
        seeds = NEWS_SEEDS
    u = model.lm_head.weight.double()*model.model.norm.weight.double()
    u2 = u.square().sum(1)
    fitted = {}
    for seed in seeds:
        fitted[seed] = {}
        for method in methods:
            protect = random_basis(basis,seed) if method=="random" else basis
            pair,info = train(model,groups,head,protect,seed,method,120 if news else 128)
            emit("FIT",dict(name=name,seed=seed,method=method,sha256=info["sha256"],norms=info["norms"]))
            fitted[seed][method] = pair,info["norms"][1]
    del groups,basis
    torch.cuda.empty_cache()
    for src in SOURCES:
        rows = (completions(tok,root,src,count=384)[256:] if news else completions(tok,root,src))
        group = capture(model,tok,rows)
        ids = torch.tensor([r[3] for r in rows],device="cuda")
        winner = (group["y"].double()@u.T).argmax(1)
        packed(f"{name}/{src}",dict(winner=winner.tolist(),
               keys_sha=hashlib.sha256(json.dumps(group["keys"]).encode()).hexdigest()))
        for seed in seeds:
            budget = max(f[1] for f in fitted[seed].values())*(1+1e-9)
            for method,(factors,_) in fitted[seed].items():
                actual = full(model,ids,factors)
                adverse = search(model,group,factors,u,u2,budget,winner)
                key = f"{name}/{src}/{seed}/{method}"
                packed(key,dict(full=actual.tolist(),probes=adverse,budget=budget))
                print("COVERAGE",key,int((winner==actual).sum()),flush=True)
        del group


def replay():
    start = time.monotonic()
    emit("META",dict(mode="joint_replay",rev=REV,torch=torch.__version__))
    for news in (False,True):
        experiment(news)
        torch.cuda.empty_cache()
    emit("DONE",dict(elapsed=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
                     peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    replay()
