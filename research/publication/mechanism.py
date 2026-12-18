"""Qwen3.5 retrieval prompts and last-position memory interventions."""
import base64
import hashlib
import json
import math
import string
import zlib

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_recurrent_gated_delta_rule

MODEL = "Qwen/Qwen3.5-0.8B"
REV = "2fc06364715b967f1860aea9cf38778875588b17"
DEVICE = "cuda"
NAMES = ("John Mary Tom James Sarah David Emma Mike Anna Paul Jane Jack Peter Robert Linda Mark Lisa "
         "William George Alice Bob Alex Daniel Edward Charles Lucy Henry Frank Laura Eric David Alan Chris "
         "Kevin Martin Andrew Scott Richard Sam Jim Ben Julia Susan Adam Jacob Brian Steve Ryan Rose "
         "Joe Grace Lily Carol Tony Diana Victor Max Jason Nick Kate Roger Bill Kevin Carl Ray David Leo "
         "Nancy Tim Joseph Thomas Steven Rachel Simon Harry Matt Mike Luke Jenny Maria Patrick Michael "
         "Andrew Jennifer Chris Kevin Arthur Jason Andy Daniel Barbara Donald Jordan Jeff Kevin Alan")
WORDS = "red blue green black white brown yellow orange purple pink gold silver gray dark light violet"


def emit(tag,value):
    print(tag,json.dumps(value,separators=(",",":"),allow_nan=False),flush=True)


def pack(key,row):
    data = json.dumps(row,separators=(",",":"),allow_nan=False).encode()
    s = base64.b64encode(zlib.compress(data,6)).decode()
    digest = hashlib.sha256(data).hexdigest()
    for p in range(0,len(s),9000):
        emit("PACK",[key,digest,p,len(s),s[p:p+9000]])


def init():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(3433)
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL,revision=REV,dtype=torch.float32,attn_implementation="sdpa").eval().requires_grad_(False).to(DEVICE)
    body,head = model.model.language_model,model.lm_head.weight
    assert len(body.layers)==24 and body.layers[22].linear_attn.head_k_dim==128
    assert body.layers[23].self_attn is not None and len(head)==248320
    assert head.data_ptr()==body.embed_tokens.weight.data_ptr()
    return tok,body,head


def tid(tok,s):
    ids = tok.encode(s,add_special_tokens=False)
    if len(ids)!=1 or tok.decode(ids)!=s:
        raise ValueError(s)
    return ids[0]


def prompts(tok,part,style,groups,offset=0):
    seed = {"pilot":3640,"discovery":3671,"test":3691,"challenge":3719}[part]+style*10000+offset
    rng = np.random.default_rng(seed)
    pool = list(dict.fromkeys(x for x in NAMES.split() if len(tok.encode(" "+x,add_special_tokens=False))==1))
    names = pool[:10] if part=="pilot" else pool[10:28] if part=="discovery" else pool[28:]
    options = list(string.ascii_uppercase) if style%2==0 else WORDS.split()
    vals = [x for x in options if len(tok.encode(" "+x,add_special_tokens=False))==1]
    rows = []
    for i in range(groups):
        count = 4 if i%2==0 else 8
        keys = rng.choice(names,count,replace=False).tolist()
        values = rng.choice(vals,count,replace=False).tolist()
        first,second = rng.choice(count,2,replace=False).tolist()
        for swap in (False,True):
            if swap:
                values[first],values[second] = values[second],values[first]
            noun = "letter" if style%2==0 else "color"
            table = "".join(f"\n- {k}: {v}" for k,v in zip(keys,values))
            if style<2:
                text = f"Each person has one {noun}.{table}\nThe {noun} assigned to {keys[first]} is"
            elif style<4:
                text = f"Assignments by name:{table}\nQuestion: What is the {noun} for {keys[first]}?\nAnswer:"
            else:
                text = f"Here is the {noun} list.{table}\nI checked the list. For {keys[first]} the {noun} is"
            ids = tok.encode(text,add_special_tokens=False)
            a,b = [tid(tok," "+values[j]) for j in (first,second)]
            assert ids+[a]==tok.encode(text+" "+values[first],add_special_tokens=False)
            rows.append(dict(text=text,ids=ids,pair=f"{part}/{style}/{i}",swap=swap,
                             size=count,positions=[first,second],target=a,rival=b))
    return rows


def batches(rows,n=16):
    lengths = sorted(set(len(r["ids"]) for r in rows))
    for length in lengths:
        ids = [i for i,r in enumerate(rows) if len(r["ids"])==length]
        for start in range(0,len(ids),n):
            ix = ids[start:start+n]
            yield ix,torch.tensor([rows[i]["ids"] for i in ix],device=DEVICE)


def lowrank(x,adapter):
    a,b = adapter
    return (x@a.T)@b.T


def intervene(body,ids,unit=None,grad=False,update=None,check=False):
    """Remove one term from the raw read, leaving the memory state untouched."""
    site = body.layers[22].linear_attn
    original = site.chunk_gated_delta_rule
    saved = {}
    handles = []

    def capture(q,k,v,**kw):
        assert kw["initial_state"] is None and kw["use_qk_l2norm_in_kernel"]
        kw["output_final_state"] = True
        core,state = original(q,k,v,**kw)
        query = l2norm(q[:,-1],dim=-1,eps=1e-6)/math.sqrt(q.shape[-1])
        recon = (query.unsqueeze(-1)*state).sum(2)
        saved["reconstruction"] = (core[:,-1]-recon).abs().max().item()
        if check:
            recurrent,s = torch_recurrent_gated_delta_rule(q,k,v,**kw)
            saved["sequential"] = (recurrent[:,-1]-core[:,-1]).abs().max().item()
            saved["state_error"] = (s-state).abs().max().item()
        if grad:
            core = core.detach().requires_grad_(True)
            saved.update(core=core,state=state.detach(),query=query.detach())
        if unit is not None:
            h,d = unit
            contribution = ((query[:,h]@d)[:,None]*(state[:,h].transpose(1,2)@d))
            saved["size"] = contribution.norm(dim=1)
            saved["amplitude"] = query[:,h]@d
            core = core.clone()
            core[:,-1,h] -= contribution
        return core,state

    def save_project(module,inputs,y):
        saved["h"] = inputs[0][:,-1].detach()
        if update is not None:
            return y+lowrank(inputs[0],update)

    def save_norm(module,inputs,y):
        saved["y"] = inputs[0][:,-1].detach()

    site.chunk_gated_delta_rule = capture
    handles.append(body.layers[-1].mlp.down_proj.register_forward_hook(save_project))
    handles.append(body.norm.register_forward_hook(save_norm))
    try:
        hidden = body(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
    finally:
        site.chunk_gated_delta_rule = original
        for hook in handles:
            hook.remove()
    saved["hidden"] = hidden
    return saved


def scores(body,head,rows):
    terms = []
    for ix,ids in batches(rows):
        d = intervene(body,ids,grad=True)
        delta = head[[rows[i]["target"] for i in ix]]-head[[rows[i]["rival"] for i in ix]]
        gradient = torch.autograd.grad((d["hidden"]*delta).sum(),d["core"])[0][:,-1]
        terms.append((ix,d["query"],d["state"],gradient))
    return terms


def rank_units(terms,rotation):
    # Result for a basis whose columns are candidate read directions.
    per_head = []
    for _,q,state,g in terms:
        query = torch.einsum("bhi,hij->bhj",q,rotation)
        response = torch.einsum("bhiv,bhv->bhi",state,g)
        score = query*torch.einsum("bhi,hij->bhj",response,rotation)
        per_head.append(score)
    return torch.cat(per_head).abs().mean(0)


def native():
    return torch.eye(128,device=DEVICE).expand(16,-1,-1)


@torch.no_grad()
def panel(body,head,rows,unit=None,update=None,check=False):
    result = {}
    errors = {}
    for ix,ids in batches(rows):
        d = intervene(body,ids,unit,update=update,check=check)
        for k in ("reconstruction","sequential","state_error"):
            if k in d:
                errors[k] = max(errors.get(k,0),d[k])
        logits = d["hidden"]@head.T
        ref = torch.arange(len(ix),device=DEVICE)
        target = [rows[i]["target"] for i in ix]
        rival = [rows[i]["rival"] for i in ix]
        top = logits.topk(2,dim=1)
        d["winner"] = top.indices[:,0]
        d["gap"] = top.values[:,0]-top.values[:,1]
        d["margin"] = logits[ref,target]-logits[ref,rival]
        for k in ("winner","gap","margin","size","amplitude","h","y"):
            if k not in d:
                continue
            if k not in result:
                result[k] = d[k].new_empty((len(rows),*d[k].shape[1:]))
            result[k][ix] = d[k]
    result["errors"] = errors
    return result
