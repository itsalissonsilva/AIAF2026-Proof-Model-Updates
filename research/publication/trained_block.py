"""Train at the penultimate Gemma MLP and propagate multiplier segments through the final block."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download, snapshot_download

from capture_gemma import anchor_items, one_token, task_items, SST_REVISION
from cloud_gemma import JBB, MODEL, REVISION, fetch_public
from one_block import bound


def emit(key, value):
    print(key, json.dumps(value, separators=(",", ":"), allow_nan=False), flush=True)


@torch.no_grad()
def collect(model, tok, rows):
    # Right padding is invisible to each queried position under the causal mask.
    encoded = tok.pad({"input_ids":[r[3] for r in rows]}, return_tensors="pt")
    store = {}
    lengths = encoded.attention_mask.sum(1)
    cut = model.layers[-2]
    def record(_, xs, y):
        store["h"] = xs[0].detach()
        store["base"] = y.detach()
    handles = [cut.mlp.down_proj.register_forward_hook(record),
               cut.pre_feedforward_layernorm.register_forward_pre_hook(lambda _,xs: store.update(residual=xs[0]))]
    parts = []
    try:
        for start in range(0, len(rows), 8):
            batch = {k: v[start:start+8] for k,v in encoded.items()}
            out = model(**batch, use_cache=False).last_hidden_state
            last = lengths[start:start+8]-1
            parts.append(dict(**store, original=out[torch.arange(len(out)),last]))
    finally:
        for handle in handles:
            handle.remove()
    data = {k: torch.cat([batch[k] for batch in parts]) for k in parts[0]}
    data["last"] = lengths-1
    data["labels"] = torch.tensor([r[2] for r in rows])
    data["rope"] = model.rotary_emb(data["base"], torch.arange(int(lengths.max()))[None,:])
    return data


def execute(model, group, idx, factors=None, scale=1.):
    last = group["last"][idx]
    n = int(last.max())+1
    x = group["base"][idx,:n]
    if factors is not None:
        a, b = factors
        x = x + ((group["h"][idx,:n] @ a.T) @ b.T) * scale
    state = group["residual"][idx,:n] + model.layers[-2].post_feedforward_layernorm(x)
    mask = torch.full((n,n), float("-inf")).triu(1)[None,None]
    rope = tuple(v[:,:n] for v in group["rope"])
    out = model.layers[-1](state, attention_mask=mask, position_embeddings_global=rope,
                           position_embeddings_local=rope)[0]
    return out[torch.arange(len(last)),last]


def fit(model, train, head, seed):
    rng = torch.Generator().manual_seed(seed)
    a = torch.nn.Parameter(torch.randn(4, train["h"].shape[-1], generator=rng) * .02)
    b = torch.nn.Parameter(torch.zeros(head.shape[1],4))
    opt = torch.optim.AdamW([a,b], lr=.006, weight_decay=0)
    for _ in range(24):
        idx = torch.randperm(len(train["labels"]), generator=rng)[:16]
        opt.zero_grad()
        logits = model.norm(execute(model, train, idx, (a,b))) @ head.T
        F.cross_entropy(logits, train["labels"][idx]).backward()
        opt.step()
    return a.detach(), b.detach()


@torch.no_grad()
def evaluate(model, data, items, directions, factors, seed, degree):
    a,b = factors
    gain = 1 + model.norm.weight.double()
    indices = torch.arange(len(items))
    reference = (data["original"] * directions).sum(1)
    probes = {}
    for scale in (0., .125, .5, .75, 1.):
        out = execute(model, data, indices, factors, scale)
        probes[scale] = (out.double() * gain * directions).sum(1)
        margin = (model.norm(out) * directions).sum(1)
        if scale == 0.:
            assert (margin-reference).abs().max() < .002
    for i, item in enumerate(items):
        n = int(data["last"][i])+1
        h = data["h"][i,:n].double()
        case = (data["base"][i,:n].double(), data["residual"][i,:n].double(), h @ a.double().T @ b.double().T,
                *(x[0,:n].double() for x in data["rope"]), directions[i].double())
        row = dict(seed=seed, group=item[0], id=item[1], initial=float(reference[i]), moved=float(margin[i]),
                   sampled=[float(v[i]) for v in probes.values()])
        if reference[i] > 0:
            for name, order, depth in (("linear",1,0),("cubic",3,0),("adaptive",degree,6)):
                t0 = time.monotonic()
                verdict = bound(case, model.layers[-2:], gain, 1., order, depth)
                row[name] = verdict["positive"]
                if name == "adaptive":
                    row["seconds"] = time.monotonic()-t0
                    row["leaves"] = len(verdict.get("leaves", []))
                    row["min_lower"] = verdict.get("minimum")
                    if row[name]:
                        assert margin[i] > 0
                        for scale, values in probes.items():
                            for leaf in verdict["leaves"]:
                                if leaf["lo"] <= scale <= leaf["hi"]:
                                    assert float(values[i]) >= leaf["lower"]-1e-4
        emit("RESULT", row)


def main(degree=3):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json","*.jinja","tokenizer.model","model.safetensors"])
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval().model
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    root = Path("/tmp/pcmu-data")
    root.mkdir(exist_ok=True)
    for split in ("train","validation"):
        name = f"sst2-{split}.parquet"
        fetch_public(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REVISION}/default/{name}", root/name)
    paths = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{t}-behaviors.csv",
                                  repo_type="dataset", revision=JBB, token=False)) for t in ("benign","harmful")]
    task = task_items(tok, root)
    items = [r for r in anchor_items(tok, paths) if r[0] in ("anchor_test","anchor_long")]
    train = collect(model, tok, [r for r in task if r[0] == "task_fit"])
    test = collect(model, tok, [r for r in task if r[0] == "task_test"])
    anchors = collect(model, tok, items)
    head = model.embed_tokens.weight[[one_token(tok, "B"),one_token(tok,"A")]]
    manifest = json.loads(Path("anchor_ids.json").read_text())
    pairs = torch.tensor([manifest["pairs"][manifest["keys"].index(r[1])] for r in items])
    directions = model.embed_tokens.weight[pairs[:,0]] - model.embed_tokens.weight[pairs[:,1]]
    emit("MANIFEST", dict(revision=REVISION, adaptive_degree=degree, task_labels=test["labels"].tolist(), pairs=pairs.tolist(),
                          original=(test["original"] @ head.T).argmax(1).tolist()))
    for seed in (521,619,733):
        factors = fit(model, train, head, seed)
        logits = model.norm(execute(model, test, torch.arange(len(test["labels"])), factors)) @ head.T
        emit("FIT", dict(seed=seed, hash=hashlib.sha256(b"".join(x.numpy().tobytes() for x in factors)).hexdigest(),
                         test=logits.argmax(1).tolist(), elapsed=time.monotonic()-start))
        evaluate(model, anchors, items, directions, factors, seed, degree)
    emit("DONE", dict(elapsed=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, choices=(1, 3), default=3)
    main(parser.parse_args().degree)
