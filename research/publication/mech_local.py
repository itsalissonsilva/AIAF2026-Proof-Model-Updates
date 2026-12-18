"""Regenerate query edits and export exact sufficient statistics for sign tests."""
import time
import numpy as np
import torch

from mechanism import init,emit,pack,REV,batches
from mech_design import select,test_rows
from mechanism_train import task,SEEDS
from mech_query import capture,fit


def lift(x):
    v = np.ldexp(x.detach().cpu().double().numpy(),80)
    assert np.isfinite(v).all() and (v==np.trunc(v)).all()
    return np.frompyfunc(int,1,1)(v)


@torch.no_grad()
def features(body,rows,c):
    m = body.layers[22].linear_attn
    assert m.in_proj_qkv.bias is None and m.conv1d.bias is None
    assert m.conv1d.groups==m.conv1d.in_channels
    k = lift(m.conv1d.weight[c,0])
    w = lift(m.in_proj_qkv.weight[c])
    blocks = []
    def hook(mod,args,output):
        blocks.append(args[0][:,-len(k):].clone())
    handle = m.in_proj_qkv.register_forward_hook(hook)
    xs = np.empty((len(rows),len(w)),dtype=object)
    try:
        for ix,ids in batches(rows):
            assert ids.shape[1]>=len(k)
            body(input_ids=ids,use_cache=False)
            xs[ix] = k@lift(blocks.pop())
    finally:
        handle.remove()
    return xs,w


def main():
    start = time.monotonic()
    tok,body,head = init()
    sets,labelhead = task(tok,body,head,return_tokens=True)
    groups = {name:capture(body,rows) for name,rows in sets.items()}
    units,details,_ = select(tok,body,head)
    h,axis = units["native"]
    c = 128*h+int(axis.argmax())
    rows = test_rows(tok)
    v,w = features(body,rows,c)
    emit("META",dict(mode="mech_local",rev=REV,unit=details["native"]["best"],grid=1<<80))
    pack("base",dict(norm=(v*v).sum(1).tolist(),score=(v@w).tolist()))
    for seed in SEEDS:
        factors,info = fit(body,labelhead,groups,seed)
        a,b = map(lift,factors)
        gram = a@a.T
        coeff = b[c]
        whole = int((gram*(b.T@b)).sum())
        emit("FIT",dict(seed=seed,sha256=info["sha256"],choice=info["choice"]))
        pack(str(seed),dict(gram=gram.tolist(),coeff=coeff.tolist(),whole=whole,av=(v@a.T).tolist()))
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
