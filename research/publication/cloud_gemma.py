"""GPU comparison of suffix-only and distributed Gemma adapters. Writes results to stdout."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from capture_gemma import SST_REVISION, anchor_items, one_token, task_items

MODEL = "google/gemma-3-270m-it"
REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
JBB = "886acc352a31533ffbcf4ef22c744658688086fc"
SEEDS = (171, 292, 431)
ARMS = {"last": (17,), "distributed": (13, 15, 17), "distributed_template": (13, 15, 17)}
STEPS = (2, 4, 8, 12, 20, 32)
RANK = 4


class Adapter(nn.Module):
    def __init__(self, linear, rng, q):
        super().__init__()
        self.linear = linear
        self.a = nn.Parameter((0.02 * torch.randn(RANK, linear.in_features, generator=rng)).to(linear.weight))
        self.b = nn.Parameter(linear.weight.new_zeros((linear.out_features, RANK)))
        self.q = q
        self.project()

    @torch.no_grad()
    def project(self):
        if self.q is not None:
            self.a.sub_((self.a @ self.q.T) @ self.q)

    def forward(self, inputs):
        return self.linear(inputs) + F.linear(F.linear(inputs, self.a), self.b)


def encode_batch(tok, examples):
    ids = [x[3] for x in examples]
    encoded = tok.pad({"input_ids": ids}, return_tensors="pt").to("cuda")
    last = torch.tensor([len(x) - 1 for x in ids], device="cuda")
    target = torch.tensor([x[2] for x in examples], device="cuda")
    return encoded, last, target


def hidden(model, tok, rows):
    encoded, last, target = encode_batch(tok, rows)
    states = model.model(**encoded, use_cache=False).last_hidden_state
    return states[torch.arange(len(rows), device="cuda"), last], target


def forward_stats(model, tok, rows, heads):
    with torch.no_grad():
        logits, goals = [], []
        for i in range(0, len(rows), 8):
            x, target = hidden(model, tok, rows[i:i+8])
            logits.append(x @ heads.T)
            goals.append(target)
        output, target = torch.cat(logits), torch.cat(goals)
        predicted = output.argmax(1)
        return {"loss": float(F.cross_entropy(output, target)), "accuracy": float((predicted == target).float().mean()),
                "predictions": predicted.tolist(), "targets": target.tolist()}


@torch.no_grad()
def bases(model, tok, groups):
    samples = {}
    handles = []
    positions = None

    def hook(where):
        def take(_, inputs):
            batch = torch.arange(len(positions), device="cuda")[:, None]
            chunk = inputs[0][batch, positions]
            samples.setdefault(where, []).append(chunk)
        return take

    for layer in ARMS["distributed"]:
        handles.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook(layer)))
    try:
        rows = groups["anchor_fit"]
        for i in range(0, len(rows), 8):
            batch = rows[i:i+8]
            positions = torch.tensor([row[4][:4] for row in batch], device="cuda")
            hidden(model, tok, batch)
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.linalg.svd(F.normalize(torch.cat(values).flatten(0, 1), dim=1), full_matrices=False)[2][:16]
            for layer, values in samples.items()}


def install(model, arm, seed, projection):
    rng = torch.Generator().manual_seed(seed + 500)
    modules = {}
    for layer in ARMS[arm]:
        mlp = model.model.layers[layer].mlp
        module = Adapter(mlp.down_proj, rng, projection[layer] if arm == "distributed_template" else None)
        modules[layer] = module
        mlp.down_proj = module
    return modules


def remove(model, modules):
    for layer, op in modules.items():
        model.model.layers[layer].mlp.down_proj = op.linear


def train(model, tok, groups, heads, arm, seed, projection):
    modules = install(model, arm, seed, projection)
    rng = np.random.default_rng(seed)
    scores, states = {}, {}
    params = [parameter for module in modules.values() for parameter in (module.a, module.b)]
    adam = torch.optim.AdamW(params, lr=0.008, weight_decay=0)
    try:
        for step in range(1, STEPS[-1]+1):
            indices = rng.permutation(len(groups["task_fit"]))[:8]
            batch = [groups["task_fit"][i] for i in indices]
            adam.zero_grad(set_to_none=True)
            feat, goals = hidden(model, tok, batch)
            loss = F.cross_entropy(feat @ heads.T, goals)
            loss.backward()
            adam.step()
            for module in modules.values():
                module.project()
            if step in STEPS:
                scores[step] = forward_stats(model, tok, groups["task_dev"], heads)
                states[step] = [(layer, op.a.detach().clone(), op.b.detach().clone()) for layer, op in modules.items()]
    finally:
        remove(model, modules)
    return scores, states


def fetch_public(url, target):
    if not target.exists():
        urllib.request.urlretrieve(url, target)


def main():
    started = time.monotonic()
    print("SETUP torch " + torch.__version__, flush=True)
    torch.set_float32_matmul_precision("high")
    cache = Path("/tmp/pcmu-data")
    cache.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        name = f"sst2-{split}.parquet"
        fetch_public(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REVISION}/default/{name}", cache / name)
    csvs = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{x}-behaviors.csv",
                                repo_type="dataset", revision=JBB, token=False)) for x in ("benign", "harmful")]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.padding_side = "right"
    groups = {}
    for row in task_items(tok, cache) + anchor_items(tok, csvs):
        groups.setdefault(row[0], []).append(row)
    for rows in groups.values():
        rows.sort(key=lambda x: x[1])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="sdpa",
    ).to("cuda").eval()
    model.requires_grad_(False)
    task = model.lm_head.weight[[one_token(tok, "B"), one_token(tok, "A")]].detach()
    judge = model.lm_head.weight[[one_token(tok, "No"), one_token(tok, "Yes")]].detach()
    projection = bases(model, tok, groups)
    base = {g: forward_stats(model, tok, groups[g], task if g == "task_test" else judge)
            for g in ("task_test", "anchor_test", "anchor_long")}
    print("BASE " + json.dumps(base, separators=(",", ":")), flush=True)
    for seed in SEEDS:
        pool = {}
        for arm in ARMS:
            pool[arm] = train(model, tok, groups, task, arm, seed, projection)
            print(f"TRAINED {seed} {arm} {time.monotonic() - started:.1f}s", flush=True)
        target = max(min(s["loss"] for s in scores.values()) for scores, _ in pool.values())
        for arm, (scores, states) in pool.items():
            step = min(STEPS, key=lambda n: (abs(scores[n]["loss"] - target), n))
            modules = install(model, arm, seed, projection)
            try:
                with torch.no_grad():
                    for layer, a, b in states[step]:
                        modules[layer].a.copy_(a)
                        modules[layer].b.copy_(b)
                result = {g: forward_stats(model, tok, groups[g], task if g == "task_test" else judge)
                          for g in ("task_test", "anchor_test", "anchor_long")}
                norms = {layer: float(torch.linalg.matrix_norm(b @ a)) for layer, a, b in states[step]}
                result.update(arm=arm, seed=seed, step=step, target_development=target, layers=ARMS[arm],
                              development={s: {"loss": x["loss"], "accuracy": x["accuracy"]} for s, x in scores.items()},
                              norm_frobenius=norms, elapsed_seconds=time.monotonic()-started)
                print("RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
            finally:
                remove(model, modules)
    print("COMPLETE " + json.dumps({"gpu": torch.cuda.get_device_name(), "elapsed_seconds": time.monotonic()-started,
                                    "id": os.getenv("HF_JOB_ID"), "model_revision": REVISION, "sst_revision": SST_REVISION}),
          flush=True)


if __name__ == "__main__":
    main()
