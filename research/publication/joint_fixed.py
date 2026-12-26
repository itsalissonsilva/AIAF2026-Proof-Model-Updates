"""Select checkpoints after rescaling to both deployment norms."""
import hashlib
import torch
from torch.nn import functional as F
from two_sites import suffix,predict
from joint_matched import main


def train_fixed(model,groups,head,basis,seed,method):
    rng=torch.Generator().manual_seed(seed)
    tr,dev,test=[groups[k] for k in ("train","dev","test")]
    factors=[]
    for layer in model.model.layers[-2:]:
        n,p=layer.mlp.down_proj.weight.shape
        a=torch.nn.Parameter((torch.randn(2,p,generator=rng)*.02).cuda())
        b=torch.nn.Parameter(torch.zeros(n,2,device="cuda"))
        factors.append((a,b))
    @torch.no_grad()
    def project():
        if method!="plain":
            for (a,_),q in zip(factors,basis,strict=True):
                a.sub_((a@q.T)@q)
    project()
    opt=torch.optim.AdamW([f for pair in factors for f in pair],lr=.003,weight_decay=0.)
    best=None
    grid=[]
    for step in range(1,33):
        ids=torch.randperm(len(tr["last"]),generator=rng)[:16].cuda()
        opt.zero_grad(set_to_none=True)
        y,_=suffix(model,tr,ids,factors)
        F.cross_entropy(model.model.norm(y)@head.T,tr["labels"][ids]).backward()
        opt.step()
        project()
        if step%2: continue
        with torch.no_grad():
            sizes=[float((b.double()@a.double()).norm()) for a,b in factors]
            scaled=[(a.clone(),b*(.8/n)) for (a,b),n in zip(factors,sizes)]
            pred=predict(model,dev,head,scaled)
            n=int((pred.argmax(1)==dev["labels"]).sum())
            ce=float(F.cross_entropy(pred,dev["labels"]))
            grid.append([step,sizes,n,ce])
            key=abs(n-128),ce
            if best is None or key<best[0]:
                best=key,grid[-1],[(a.clone(),b.clone()) for a,b in factors]
    with torch.no_grad():
        _,choice,pair=best
        sha=hashlib.sha256(b"".join(t.cpu().numpy().tobytes() for fp in pair for t in fp)).hexdigest()
        return pair,dict(seed=seed,method=method,choice=choice,dev_grid=grid,norms=choice[1],sha256=sha,
                     test=predict(model,test,head,pair).argmax(1).tolist())


if __name__=="__main__":
    main("joint_fixed",(7517,7541,7583,7621,7669),640,train_fixed)
