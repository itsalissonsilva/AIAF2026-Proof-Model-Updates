"""Upstream query-only LoRA and controlled edits in the actual Gated DeltaNet."""
from contextlib import contextmanager
import time

import torch
from torch.nn import functional as F

from mechanism import init,intervene,panel,emit,pack,REV,DEVICE,lowrank
from mechanism_train import task,STEPS,SCALES,SEEDS
from mech_design import select,test_rows,fields
from mech_main import fingerprint,examples


@torch.no_grad()
def capture(body,rows):
    result = []
    def hook(_,xs,y):
        result.append(xs[0])
    handle = body.layers[22].input_layernorm.register_forward_hook(hook)
    width = max(len(r[0]) for r in rows)
    tokens = torch.tensor([r[0]+[0]*(width-len(r[0])) for r in rows],device=DEVICE)
    try:
        for block in tokens.split(24):
            body(input_ids=block,use_cache=False)
    finally:
        handle.remove()
    return dict(x=torch.cat(result),ids=tokens,last=torch.tensor([len(r[0])-1 for r in rows],device=DEVICE),
                target=torch.tensor([r[1] for r in rows],device=DEVICE))


@contextmanager
def adapter(body,factors,scale=1.):
    m = body.layers[22].linear_attn
    original = m.chunk_gated_delta_rule
    def frozen(q,k,v,**kw):
        return original(q,k.detach(),v.detach(),**kw)
    def inject(module,inputs,y):
        n = m.key_dim
        return torch.cat((y[:,:,:n]+scale*lowrank(inputs[0],factors),y[:,:,n:]),dim=2)
    handle = m.in_proj_qkv.register_forward_hook(inject)
    m.chunk_gated_delta_rule = frozen
    try:
        yield
    finally:
        handle.remove()
        m.chunk_gated_delta_rule = original


def predict(body,head,data,idx):
    x = data["x"][idx]
    pos = torch.arange(x.shape[1],device=DEVICE).view(1,1,-1).expand(3,len(idx),-1)
    rope = body.rotary_emb(x,pos)
    for layer in body.layers[22:]:
        x = layer(x,position_embeddings=rope,attention_mask=None)
    return body.norm(x[torch.arange(len(idx),device=DEVICE),data["last"][idx]])@head.T


@torch.no_grad()
def all_scores(body,head,group):
    indices = torch.arange(len(group["last"]),device=DEVICE)
    return torch.cat([predict(body,head,group,i) for i in indices.split(40)])


def fit(body,head,data,seed):
    tr,dev,test = (data[k] for k in ("train","dev","test"))
    gen = torch.Generator().manual_seed(seed)
    a = torch.nn.Parameter((torch.randn(4,tr["x"].shape[-1],generator=gen)*.02).to(DEVICE))
    b = torch.nn.Parameter(torch.zeros(body.layers[22].linear_attn.key_dim,4,device=DEVICE))
    opt = torch.optim.AdamW([a,b],lr=.006,weight_decay=0.)
    best = None
    grid = []
    for step in range(1,STEPS[-1]+1):
        idx = torch.randperm(len(tr["target"]),generator=gen)[:16].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with adapter(body,(a,b)):
            logits = predict(body,head,tr,idx)
            F.cross_entropy(logits,tr["target"][idx]).backward()
        opt.step()
        if step in STEPS:
            for scale in SCALES:
                with adapter(body,(a,b),scale):
                    logits = all_scores(body,head,dev)
                n = int((logits.argmax(1)==dev["target"]).sum())
                loss = float(F.cross_entropy(logits,dev["target"]))
                key = abs(n-128),loss
                grid.append([step,scale,n,loss])
                if best is None or key<best[0]:
                    best = key,grid[-1],(a.detach().clone(),b.detach()*scale)
    _,choice,factors = best
    with adapter(body,(a,b)):
        equal = all_scores(body,head,test).argmax(1)
    with adapter(body,factors):
        selected = all_scores(body,head,test).argmax(1)
        ix = torch.arange(12,device=DEVICE)
        pos = test["last"][ix]
        hidden = body(input_ids=test["ids"][ix],use_cache=False).last_hidden_state
        err = float((hidden[ix,pos]@head.T-predict(body,head,test,ix)).abs().max().detach())
    change = factors[1].double()@factors[0].double()
    return factors,dict(seed=seed,test=selected.tolist(),equal=equal.tolist(),choice=choice,
                        grid=grid,norm=float(change.norm()),sha256=fingerprint(change),suffix_error=err)


def observe(body,head,rows,unit,verify=False):
    x = panel(body,head,rows,check=verify)
    y = panel(body,head,rows,unit,check=verify)
    return dict(**fields(x),ablated=y["margin"].tolist(),removed_winner=y["winner"].tolist(),
                amplitude=y["amplitude"].tolist(),size=y["size"].tolist())


def main():
    start = time.monotonic()
    tok,body,head = init()
    sets,labelhead = task(tok,body,head,return_tokens=True)
    groups = {name:capture(body,rows) for name,rows in sets.items()}
    units,details,_ = select(tok,body,head)
    unit = units["native"]
    rows = test_rows(tok)
    ref = panel(body,head,rows)
    ab = panel(body,head,rows,unit)
    emit("META",dict(mode="mech_query",rev=REV,unit=details["native"]["best"],
                 matched=details["matched"],test=groups["test"]["target"].tolist(),
                 baseline=all_scores(body,labelhead,groups["test"]).argmax(1).tolist()))
    pack("base",observe(body,head,rows,unit,True))
    site = body.layers[22].linear_attn
    assert site.conv1d.bias is None
    W = site.in_proj_qkv.weight[:site.key_dim]
    original = W.clone()
    for kind,u,scale in [("zero",unit,0),("negative",unit,-1),("control",units["matched"],0)]:
        j = 128*u[0]+int(u[1].argmax())
        try:
            W[j].mul_(scale)
            outcome = observe(body,head,rows,unit,True)
            pack(kind,dict(**outcome,delta_norm=float((W-original).double().norm())))
            print("EDIT",kind,int((ref["winner"].cpu()==torch.tensor(outcome["winner"])).sum()),flush=True)
        finally:
            W.copy_(original)
    for seed in SEEDS:
        factors,info = fit(body,labelhead,groups,seed)
        with adapter(body,factors):
            current = observe(body,head,rows,unit,True)
        emit("FIT",info)
        ix = examples(rows,ref,ab,current)
        # Fold into the actual weight tensor for an independent forward pass.
        try:
            W.add_(factors[1]@factors[0])
            check = observe(body,head,[rows[i] for i in ix],unit,True) if ix else None
        finally:
            W.copy_(original)
        pack(str(seed),dict(**current,indices=ix,folded=check))
        print("QUERY",seed,info["choice"],info["suffix_error"],flush=True)
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
