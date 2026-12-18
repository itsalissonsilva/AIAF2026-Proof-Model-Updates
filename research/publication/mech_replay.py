"""Replay every qualifying case in the additional sample and cross the two read terms."""
from contextlib import contextmanager
import math
import time

from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm
from mechanism import init,emit,pack,REV,panel
from mech_design import select
from mech_extension import extra
from mechanism_train import task
from mech_query import capture,fit,observe
from mech_local import features,lift


@contextmanager
def substitute(body,unit,donor):
    m = body.layers[22].linear_attn
    original = m.chunk_gated_delta_rule
    h,d = unit
    def replace(q,k,v,**kw):
        raw,state = original(q,k,v,**kw)
        assert state is not None and len(q)==1
        amp = l2norm(q[:,-1,h],dim=-1,eps=1e-6)@d/math.sqrt(q.shape[-1])
        diff = (donor-amp)[:,None]*(state[:,h].transpose(1,2)@d)
        out = raw.clone()
        out[:,-1,h] += diff
        return out,state
    m.chunk_gated_delta_rule = replace
    try:
        yield
    finally:
        m.chunk_gated_delta_rule = original


def crossing(body,head,rows,unit,amps):
    margins = []
    for r,value in zip(rows,amps):
        with substitute(body,unit,value):
            margins.append(float(panel(body,head,[r])["margin"][0]))
    return margins


def main():
    import json
    from pathlib import Path
    ext = json.loads(Path("results/mech_extension.json").read_text())["rows"]
    seed = 3881
    def qualifies(i):
        old,new = ext["base"],ext[str(seed)]
        x = old["margin"][i]-old["ablated"][i]
        y = new["margin"][i]-new["ablated"][i]
        return (old["winner"][i]==new["winner"][i]==ext["prompts"][i]["target"]
                and x*y<0 and min(abs(x),abs(y))>=.05)
    indices = [i for i in range(768) if qualifies(i)]
    assert len(indices)==4
    start = time.monotonic()
    tok,body,head = init()
    sets,labelhead = task(tok,body,head,return_tokens=True)
    groups = {name:capture(body,rows) for name,rows in sets.items()}
    units,details,_ = select(tok,body,head)
    unit = units["native"]
    all_rows = extra(tok)
    rows = [all_rows[i] for i in indices]
    factors,info = fit(body,labelhead,groups,seed)
    emit("META",dict(mode="mech_replay",rev=REV,unit=details["native"]["best"],indices=indices,
                     seed=seed,sha256=info["sha256"],grid=1<<80))
    c = unit[0]*128+int(unit[1].argmax())
    v,w = features(body,rows,c)
    a,b = map(lift,factors)
    pack("local",dict(gram=(a@a.T).tolist(),coeff=b[c].tolist(),av=(v@a.T).tolist(),score=(v@w).tolist()))
    base = observe(body,head,rows,unit,True)
    pack("base",base)
    m = body.layers[22].linear_attn
    weights = m.in_proj_qkv.weight[:m.key_dim]
    original = weights.clone()
    try:
        weights.add_(factors[1]@factors[0])
        post = observe(body,head,rows,unit,True)
        pack("post",post)
        pack("post_with_base",crossing(body,head,rows,unit,base["amplitude"]))
        pack("post_removed",crossing(body,head,rows,unit,[0.]*len(rows)))
    finally:
        weights.copy_(original)
    pack("base_with_post",crossing(body,head,rows,unit,post["amplitude"]))
    pack("base_removed",crossing(body,head,rows,unit,[0.]*len(rows)))
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
