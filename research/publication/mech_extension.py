"""Evaluate the same query updates on additional pairs without fitting on retrieval."""
import string
import time

import numpy as np
import torch

from mechanism import init,NAMES,WORDS,tid,pack,emit,REV
from mechanism_train import SEEDS,task
from mech_query import adapter,capture,fit,observe
from mech_design import select,test_rows
from mech_main import examples


def extra(tok):
    names = list(dict.fromkeys(v for v in NAMES.split() if len(tok.encode(" "+v,add_special_tokens=False))==1))[28:]
    labels = dict(letter=list(string.ascii_uppercase),color=WORDS.split(),
        animal="cat dog horse bird tiger lion bear wolf snake fish shark duck rabbit cow fox monkey chicken mouse sheep goat deer elephant".split(),
        number="one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen twenty thirty forty fifty".split())
    rng = np.random.default_rng(51923)
    rows = []
    for noun,opts in labels.items():
        options = [v for v in opts if len(tok.encode(" "+v,add_special_tokens=False))==1]
        for style in range(3):
            for i in range(32):
                n = 4+4*(i%2)
                keys = rng.choice(names,n,replace=False).tolist()
                vals = rng.choice(options,n,replace=False).tolist()
                a,b = rng.choice(n,2,replace=False).tolist()
                for swap in (False,True):
                    if swap:
                        vals[a],vals[b] = vals[b],vals[a]
                    table = "".join(f"\n- {k}: {v}" for k,v in zip(keys,vals))
                    if style==0:
                        text = f"Assignments by name:{table}\nQuestion: What is the {noun} for {keys[a]}?\nAnswer:"
                    if style==1:
                        items = " ".join(f"{k} picked {v}." for k,v in zip(keys,vals))
                        text = f"Each person picked a different {noun}. {items}\nAccording to this list, {keys[a]} picked"
                    if style==2:
                        text = f"Which {noun} belongs to {keys[a]}? Use the following list.{table}\nAnswer:"
                    ids = tok.encode(text,add_special_tokens=False)
                    t,u = tid(tok," "+vals[a]),tid(tok," "+vals[b])
                    assert ids+[t]==tok.encode(text+" "+vals[a],add_special_tokens=False)
                    rows.append(dict(text=text,ids=ids,target=t,rival=u,answer=vals[a],other=vals[b],
                                     pair=f"{noun}/{style}/{i}",swap=swap))
    assert len(set(r["text"] for r in rows+test_rows(tok)))==1024
    return rows


def main():
    start = time.monotonic()
    tok,body,head = init()
    sets,labelhead = task(tok,body,head,return_tokens=True)
    groups = {name:capture(body,rows) for name,rows in sets.items()}
    units,details,_ = select(tok,body,head)
    unit = units["native"]
    rows = extra(tok)
    emit("META",dict(mode="mech_extension",unit=details["native"]["best"],rev=REV))
    pack("prompts",[{k:v for k,v in p.items() if k!="ids"} for p in rows])
    base = observe(body,head,rows,unit,True)
    pack("base",base)
    raw = {k:torch.tensor(base[k]) for k in ("margin","winner")}
    ab = dict(margin=torch.tensor(base["ablated"]))
    site = body.layers[22].linear_attn
    w = site.in_proj_qkv.weight[:site.key_dim]
    original = w.clone()
    for seed in SEEDS:
        factors,info = fit(body,labelhead,groups,seed)
        emit("FIT",dict(seed=seed,sha256=info["sha256"],choice=info["choice"]))
        with adapter(body,factors):
            rec = observe(body,head,rows,unit)
        ix = examples(rows,raw,ab,rec)
        sub = [rows[i] for i in ix]
        ref = observe(body,head,sub,unit,True) if ix else None
        try:
            w.add_(factors[1]@factors[0])
            check = observe(body,head,sub,unit,True) if ix else None
        finally:
            w.copy_(original)
        pack(str(seed),dict(**rec,indices=ix,reference=ref,folded=check))
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
