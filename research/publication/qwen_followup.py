"""Paired Qwen adaptation and whole-vocabulary sensitivity, using public inputs only."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

from capture_gemma import TASK, SST_REVISION, anchor_items, capture, encode, one_token, task_items
from cloud_gemma import JBB, fetch_public
from cloud_qwen import MODEL, REV
from adapt_gemma import pca, rms, norm_sq

SEEDS = (521, 619, 733, 827, 941)
METHODS = ("plain", "template", "content", "random")


def emit(name, values):
    print(name, json.dumps(values, separators=(",", ":"), allow_nan=False), flush=True)


def fresh_test(tok, root, pilot):
    rng = np.random.default_rng(85371)
    excluded = {key for _, key, *_ in pilot}
    seen = {tuple(ids) for _, _, _, ids, _ in pilot}
    df = pd.read_parquet(root / "sst2-validation.parquet")
    samples = []
    for label in (0, 1):
        group = df[df.label == label]
        count = 0
        for idx in rng.permutation(len(group)):
            item = group.iloc[idx]
            key = f"sst2:validation:{item.idx}"
            ids, _ = encode(tok, TASK.format(" ".join(item.sentence.split())))
            if key in excluded or tuple(ids) in seen or not 16 <= len(ids) <= 70:
                continue
            samples.append(("fresh", key, label, ids, []))
            seen.add(tuple(ids))
            count += 1
            if count == 128:
                break
        assert count == 128
    return samples


def load_data(cache, training_only=False):
    cache.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        file = f"sst2-{split}.parquet"
        fetch_public(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REVISION}/default/{file}", cache / file)
    paths = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{name}-behaviors.csv",
                                  repo_type="dataset", revision=JBB, token=False)) for name in ("benign", "harmful")]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32,
                                                attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    pilot = task_items(tok, cache)
    items = [r for r in pilot + anchor_items(tok, paths) if r[0] != "task_test"]
    if training_only:
        items = [r for r in items if r[0] in ("task_fit", "task_dev", "anchor_fit")]
    else:
        items.extend(fresh_test(tok, cache, pilot))
    raw = capture(model, tok, items, 8)
    weight = model.model.layers[-1].mlp.down_proj.weight
    groups = {}
    for name, group in raw.items():
        h = torch.as_tensor(group["h"], device="cuda")
        y = torch.as_tensor(group["residual"], device="cuda") + F.linear(h, weight)
        groups[name] = (h, y, torch.as_tensor(group["labels"], device="cuda").long())
    output = model.lm_head.weight[[one_token(tok, "B"), one_token(tok, "A")]]
    params = model.model.norm.weight, model.model.norm.variance_epsilon, output
    rows = torch.as_tensor(raw["anchor_fit"]["fit_h"], device="cuda")
    rng = torch.Generator().manual_seed(6859)
    basis = {"plain": None, "template": pca(rows[:, :4], 16), "content": pca(rows[:, 4:], 16),
             "random": torch.linalg.qr(torch.randn(rows.shape[-1], 16, generator=rng)).Q.T.cuda()}
    return tok, model, params, groups, basis, raw


def scores(group, params, a=None, b=None):
    gain, eps, head = params
    h, y, _ = group
    if a is not None:
        y = y + (h @ a.T) @ b.T
    return rms(y, gain, eps) @ head.T


def loss(group, params, a=None, b=None):
    return F.cross_entropy(scores(group, params, a, b), group[2])


def train(seed, q, groups, params):
    rng = torch.Generator().manual_seed(seed)
    h, y, labels = groups["task_fit"]
    a = torch.nn.Parameter((torch.randn(4, h.shape[1], generator=rng) * 0.02).cuda())
    b = torch.nn.Parameter(torch.zeros((y.shape[1], 4), device="cuda"))
    opt = torch.optim.AdamW([a, b], lr=0.006, weight_decay=0)
    def project():
        if q is not None:
            with torch.no_grad():
                a.sub_((a @ q.T) @ q)
    project()
    path = []
    for step in range(1, 25):
        idx = torch.randperm(len(h), generator=rng)[:16].cuda()
        opt.zero_grad()
        loss((h[idx], y[idx], labels[idx]), params, a, b).backward()
        opt.step()
        project()
        with torch.no_grad():
            dev = float(loss(groups["task_dev"], params, a, b))
            path.append((dev, step, a.detach().clone(), b.detach().clone()))
    return path


def match(path, target, dev, params):
    candidates = [x for x in path if x[0] <= target]
    if not candidates:
        return (*min(path, key=lambda x: x[0]), 1.)
    ce, step, a, b = max(candidates, key=lambda x: x[0])
    if target - ce < 1e-6 or float(loss(dev, params)) <= target:
        return ce, step, a, b, 1.
    lo, hi = 0., 1.
    for _ in range(20):
        mid = (lo + hi) / 2
        if float(loss(dev, params, a, b * mid)) > target:
            lo = mid
        else:
            hi = mid
    return float(loss(dev, params, a, b * hi)), step, a, b * hi, hi


def paired_fits(seed, basis, groups, params, methods=METHODS):
    paths = {arm: train(seed, basis[arm], groups, params) for arm in methods}
    target = max(min(v[0] for v in paths[arm]) for arm in ("plain", "template"))
    for arm in methods:
        ce, step, a, b, scale = match(paths[arm], target, groups["task_dev"], params)
        digest = hashlib.sha256(a.cpu().numpy().tobytes() + b.cpu().numpy().tobytes()).hexdigest()
        yield arm, a, b, paths[arm][-1][2:], dict(seed=seed, arm=arm, target=target, dev=ce,
            step=step, scale=scale, within=abs(ce-target) <= .01, better_target=target < float(loss(groups["task_dev"], params)),
            path=[p[0] for p in paths[arm]], factors_sha256=digest, norm=float(norm_sq(a, b).sqrt()))


def reference(model, groups, params, raw):
    # The final RMS denominator is common to every token. Work with numerators.
    u = model.lm_head.weight.double() * params[0].double()
    h, y, _ = [torch.cat([groups[k][i] for k in ("anchor_test", "anchor_long")]).double() for i in range(3)]
    z = y @ u.T
    top = z.topk(2, dim=1)
    winner, runner = top.indices.T
    gap = top.values[:, :1] - z
    gap.scatter_(1, winner[:, None], float("inf"))
    assert (gap > 0).all()
    # Check the trace reconstruction against the model's own final normalized state.
    hidden = torch.as_tensor(np.concatenate([raw[k]["hidden"] for k in ("anchor_test", "anchor_long")]), device="cuda")
    original = (hidden @ model.lm_head.weight.T).argmax(1)
    emit("BASE", dict(winner=winner.tolist(), runner=runner.tolist(), lengths=[int(x) for k in ("anchor_test", "anchor_long")
                    for x in raw[k]["lengths"]], mismatch=int((original != winner).sum()), vocab=u.shape[0]))
    sensitivity = torch.cdist(u[winner], u)
    return h, u, winner, runner, gap, sensitivity


def evaluate(ref, a, b):
    h, u, winner, runner, gap, sensitivity = ref
    a, b = a.double(), b.double()
    ah = h @ a.T
    radius = b.norm() * ah.norm(dim=1)
    global_radius = b.norm() * a.norm() * h.norm(dim=1)
    basis = torch.linalg.qr(b).Q
    projected = u @ basis
    restricted = torch.cdist(projected[winner], projected)
    shift = (ah @ b.T) @ u.T
    fixed = (gap + shift.gather(1, winner[:, None]) - shift).amin(1)
    full = gap - radius[:, None] * sensitivity
    worst = full.min(1)
    span = (gap - radius[:, None] * restricted).amin(1)
    global_lower = (gap - global_radius[:, None] * sensitivity).amin(1)
    top_two = full.gather(1, runner[:, None]).flatten()
    assert (fixed + 1e-7 >= span).all() and (span + 1e-7 >= worst.values).all()
    assert (worst.values + 1e-7 >= global_lower).all()
    return {key: value.tolist() for key, value in dict(fixed=fixed, family=worst.values, restricted=span,
            global_lower=global_lower, top_two=top_two, competitor=worst.indices, radius=radius).items()}


def main():
    start = time.monotonic()
    torch.set_float32_matmul_precision("highest")
    tok, model, params, groups, basis, raw = load_data(Path("/tmp/pcmu-data"))
    test = groups["fresh"]
    emit("MANIFEST", dict(model=REV, sst=SST_REVISION, jbb=JBB, seeds=SEEDS, torch=torch.__version__,
         items={key: group["keys"].tolist() for key, group in raw.items()},
         labels=test[2].tolist(), original=scores(test, params).argmax(1).tolist(),
         original_dev=float(loss(groups["task_dev"], params))))
    ref = reference(model, groups, params, raw)
    for seed in SEEDS:
        for arm, a, b, final, row in paired_fits(seed, basis, groups, params):
            row.update(test=scores(test, params, a, b).argmax(1).tolist(),
                       equal_step=scores(test, params, *final).argmax(1).tolist(),
                       test_loss=float(loss(test, params, a, b)), **evaluate(ref, a, b))
            emit("FIT", row)
    emit("DONE", dict(elapsed=time.monotonic()-start, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
