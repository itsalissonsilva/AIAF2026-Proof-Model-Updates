"""Discovery on the fitting split and fixed paired traces on held-out retrieval prompts."""
import torch
from mechanism import DEVICE,prompts,scores,rank_units,native,panel


def rotated(seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn((16,128,128),generator=rng,dtype=torch.float64)
    return torch.linalg.qr(x).Q.float().contiguous().to(DEVICE)


def select(tok,body,head):
    rows = sum((prompts(tok,"discovery",s,16) for s in (0,1)),[])
    base = panel(body,head,rows)
    terms = scores(body,head,rows)
    results,units = {},{}
    for name,basis in [("native",native())]+[(f"rotation{i}",rotated(4373+i)) for i in range(3)]:
        rank = rank_units(terms,basis)
        shortlist = rank.flatten().topk(6).indices.tolist()
        trials = []
        for c in shortlist:
            h,k = divmod(c,128)
            unit = (h,basis[h,:,k].contiguous())
            ab = panel(body,head,rows,unit)
            effect = base["margin"]-ab["margin"]
            trials.append(dict(head=h,channel=k,mean_abs=float(effect.abs().mean()),
                               mean_norm=float(ab["size"].mean()),gradient_score=float(rank[h,k])))
        best = max(trials,key=lambda x:x["mean_abs"])
        h,k = best["head"],best["channel"]
        units[name] = h,basis[h,:,k].contiguous()
        results[name] = dict(best=best,trials=trials)
    # Match an additional same-head channel only by its average read norm.
    h,d = units["native"]
    norms = torch.cat([q[:,h].abs()*s[:,h].norm(dim=2) for _,q,s,_ in terms]).mean(0)
    distance = (norms-norms[int(d.argmax())]).abs()
    distance[int(d.argmax())] = float("inf")
    j = int(distance.argmin())
    units["matched"] = h,native()[h,:,j].contiguous()
    results["matched"] = dict(head=h,channel=j,mean_norm=float(norms[j]))
    ab = panel(body,head,rows,units["native"])
    return units,results,base["h"]-ab["h"]


def test_rows(tok):
    rows = sum((prompts(tok,"test",style,32) for style in (2,3,4,5)),[])
    assert len(rows)==len(set(r["text"] for r in rows))==256
    return rows


def fields(data):
    return {k:v.tolist() if torch.is_tensor(v) else v for k,v in data.items()
            if k in ("margin","winner","gap","size","errors")}


def pair_measures(body,head,rows,base,ab,update=None):
    from mechanism import lowrank
    ids = torch.tensor([[r["target"],r["rival"]] for r in rows],device=DEVICE)
    gain = (1.+body.norm.weight.float()).double()
    w = (head[ids[:,0]].double()-head[ids[:,1]].double())*gain
    def read(data):
        y = data["y"].double()
        if update is not None:
            y = y+lowrank(data["h"].double(),tuple(x.double() for x in update))
        numerator = (y*w).sum(1)
        margin = numerator/(y.square().mean(1)+body.config.rms_norm_eps).sqrt()
        return numerator,margin
    a,m = read(base)
    b,n = read(ab)
    return dict(numerator=(a-b).tolist(),margin=m.tolist(),ablated=n.tolist())
