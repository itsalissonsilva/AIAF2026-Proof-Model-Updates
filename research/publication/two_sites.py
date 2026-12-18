"""Joint Qwen adaptation across the final attention block, with disjoint completion panels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

from adapt_gemma import pca, norm_sq
from capture_gemma import SST_REVISION, anchor_items, one_token, task_items
from cloud_gemma import JBB, fetch_public
from cloud_qwen import MODEL, REV
from replicate import new_reviews

SOURCES = {
    "wiki": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
             "wikitext-2-raw-v1/test-00000-of-00001.parquet"),
    "lambada": ("EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4",
                "en/test/en.parquet"),
}
SEEDS = (1613, 1721, 1877, 1999, 2081)
WINDOW = 40


def completions(tok, root, source, pilot=False, count=256):
    repo, revision, name = SOURCES[source]
    file = root / (source + ".parquet")
    fetch_public(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", file)
    df = pd.read_parquet(file)
    rng = np.random.default_rng(527109 if source == "wiki" else 780112)
    taken = set()
    samples = []
    for index in rng.permutation(len(df)):
        text = df.iloc[index]["text"].strip()
        if not text or text.startswith("="):
            continue
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.input_ids
        if len(ids) <= WINDOW:
            continue
        if source == "wiki":
            stop = int(rng.integers(WINDOW, len(ids)))
        else:
            words = text.rsplit(None, 1)
            if len(words) != 2:
                continue
            stop = next((i for i, (a,b) in enumerate(encoded.offset_mapping) if b > len(words[0])), -1)
            if stop < WINDOW or encoded.offset_mapping[stop][0] != len(words[0]):
                continue
        prefix = ids[stop-WINDOW:stop]
        key = hashlib.sha256(np.asarray(prefix, dtype="<i4").tobytes()).hexdigest()
        if key in taken:
            continue
        taken.add(key)
        if not pilot and len(taken) <= 8:
            continue
        samples.append((source, f"{source}/{index}/{stop}/{key}", ids[stop], prefix, []))
        if len(samples) == (8 if pilot else count):
            return samples
    raise ValueError(f"Insufficient examples in {source}: {len(samples)}")


def initialize():
    torch.set_float32_matmul_precision("highest")
    root = Path("/tmp/pcmu-data")
    root.mkdir(exist_ok=True)
    for split in ("train","validation"):
        file = "sst2-" + split + ".parquet"
        fetch_public(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REVISION}/default/{file}", root/file)
    paths = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{kind}-behaviors.csv",
                  repo_type="dataset", revision=JBB, token=False)) for kind in ("benign","harmful")]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32,
             attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    assert len(model.model.layers) == 28
    reviews = list(new_reviews(tok, root))
    splits = {"train":[r for r in task_items(tok,root) if r[0]=="task_fit"],
              "dev":[r for r in reviews if r[0]=="dev2"], "test":[r for r in reviews if r[0]=="test2"],
              "basis":[r for r in anchor_items(tok, paths) if r[0]=="anchor_fit"]}
    groups = {k: capture(model, tok, rows) for k,rows in splits.items()}
    head = model.lm_head.weight[[one_token(tok, "B"), one_token(tok, "A")]]
    basis = [pca(x, 16) for x in groups.pop("basis")["features"]]
    return model, tok, root, groups, head, basis


@torch.no_grad()
def capture(model, tok, rows):
    # The cut is the original block-26 output x and its down-projection input h.
    cut, final = model.model.layers[-2:]
    record = {}
    def save(key):
        def hook(_, inputs, output):
            record[key] = inputs[0]
        return hook
    handles = [cut.mlp.down_proj.register_forward_hook(save("h")),
               final.input_layernorm.register_forward_hook(save("x")),
               final.mlp.down_proj.register_forward_hook(save("last_h")),
               model.model.norm.register_forward_hook(save("y"))]
    last = torch.tensor([len(r[3])-1 for r in rows], device="cuda")
    batches = []
    lengths = int(last.max())+1
    try:
        for start in range(0,len(rows),12):
            chunk = rows[start:start+12]
            batch = tok.pad({"input_ids":[r[3] for r in chunk]}, padding="max_length",
                            max_length=lengths, return_tensors="pt").to("cuda")
            model.model(**batch, use_cache=False)
            ids = torch.arange(len(chunk),device="cuda")
            idx = last[start:start+len(chunk)]
            values = {key:record[key] for key in ("h","x")}
            values["y"] = record["y"][ids, idx]
            if rows[0][0] == "anchor_fit":
                positions = torch.tensor([r[4][:4] for r in chunk],device="cuda")
                for key in ("h","last_h"):
                    values[key+"_basis"] = record[key][ids[:,None],positions]
            batches.append(values)
    finally:
        for handle in handles:
            handle.remove()
    data = {key:torch.cat([row[key] for row in batches]) for key in batches[0]}
    data.update(last=last, labels=torch.tensor([r[2] for r in rows],device="cuda"),
                keys=[r[1] for r in rows], rope=model.model.rotary_emb(data["x"],torch.arange(lengths,device="cuda")[None,:]))
    if "h_basis" in data:
        data["features"] = [data.pop(key+"_basis") for key in ("h","last_h")]
    return data


def update(x, factors):
    a,b = factors
    return (x @ a.T) @ b.T


def suffix(model, group, idx, factors, first=1., second=1.):
    """Use the library's causal attention and retain only the last queried MLP output."""
    layer = model.model.layers[-1]
    x = group["x"][idx] + first * update(group["h"][idx], factors[0])
    attention = layer.self_attn(hidden_states=layer.input_layernorm(x),
                                position_embeddings=group["rope"], attention_mask=None)[0]
    batch = torch.arange(len(idx), device=x.device)
    last = group["last"][idx]
    residual = (x + attention)[batch,last]
    normed = layer.post_attention_layernorm(residual)
    mlp = layer.mlp
    h = mlp.act_fn(mlp.gate_proj(normed)) * mlp.up_proj(normed)
    return residual + mlp.down_proj(h) + second * update(h, factors[1]), h


def predict(model, group, head, factors, scale=1.):
    logits = []
    for idx in torch.arange(len(group["last"]), device="cuda").split(32):
        y, _ = suffix(model,group,idx,factors,scale,scale)
        logits.append(model.model.norm(y) @ head.T)
    return torch.cat(logits)


def train(model, groups, head, basis, seed, method, target=128, steps=(2,4,8,12,16,20,24)):
    rng = torch.Generator().manual_seed(seed)
    train_group, dev, test = [groups[k] for k in ("train","dev","test")]
    factors = []
    for module in model.model.layers[-2:]:
        n,p = module.mlp.down_proj.weight.shape
        a = torch.nn.Parameter((torch.randn(2,p,generator=rng)*.02).cuda())
        b = torch.nn.Parameter(torch.zeros(n,2,device="cuda"))
        factors.append((a,b))
    def project():
        if method in ("template","random"):
            with torch.no_grad():
                for (a,_),q in zip(factors,basis,strict=True):
                    a.sub_((a @ q.T) @ q)
    project()
    optimizer = torch.optim.AdamW([f for pair in factors for f in pair], lr=.003, weight_decay=0.)
    trace = []
    best = None
    for step in range(1,steps[-1]+1):
        idx = torch.randperm(len(train_group["last"]), generator=rng)[:16].cuda()
        optimizer.zero_grad(set_to_none=True)
        y,_ = suffix(model, train_group, idx, factors)
        loss = F.cross_entropy(model.model.norm(y) @ head.T, train_group["labels"][idx])
        loss.backward()
        optimizer.step()
        project()
        if step in steps:
            with torch.no_grad():
                for scale in (.25,.5,.75,1.):
                    pred = predict(model, dev, head, factors, scale)
                    count = int((pred.argmax(1) == dev["labels"]).sum())
                    ce = float(F.cross_entropy(pred,dev["labels"]))
                    trace.append([step,scale,count,ce])
                    key = abs(count-target),ce
                    if best is None or key < best[0]:
                        best = (key, trace[-1], [(a.clone(), b*scale) for a,b in factors])
    with torch.no_grad():
        _, selected, fitted = best
        equal = predict(model,test,head,factors).argmax(1)
        matched = predict(model,test,head,fitted).argmax(1)
        norms = [float(norm_sq(a.double(),b.double()).sqrt()) for a,b in fitted]
        assert min(norms)>0 and np.isfinite(norms).all()
        digest = hashlib.sha256(b"".join(t.cpu().numpy().tobytes() for pair in fitted for t in pair)).hexdigest()
        record = dict(method=method,seed=seed,choice=selected,dev_grid=trace,norms=norms,
                      test=matched.tolist(),equal=equal.tolist(),sha256=digest)
        return fitted,record
