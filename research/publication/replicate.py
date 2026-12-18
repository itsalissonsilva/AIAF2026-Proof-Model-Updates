"""Independent items, development accuracy targeting and effective-matrix row-space families."""
from pathlib import Path
import csv
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from huggingface_hub import hf_hub_download

from capture_gemma import TASK, CONTEXT, ANCHOR, anchor_items, capture, encode, prompt_digest, task_items
from cloud_gemma import JBB
from qwen_followup import load_data, train, match, emit, fresh_test, scores, reference, loss, norm_sq

SEEDS = (1103, 1193, 1279, 1361, 1483)


def new_reviews(tok, root):
    pilot = task_items(tok, root)
    previous = pilot + fresh_test(tok, root, pilot)
    excluded = {r[1] for r in previous}
    seen = {tuple(r[3]) for r in previous}
    rng = np.random.default_rng(21035)
    frame = pd.read_parquet(root / "sst2-validation.parquet")
    for label in (0, 1):
        subset = frame[frame.label == label]
        count = 0
        for idx in rng.permutation(len(subset)):
            r = subset.iloc[idx]
            key = f"sst2:validation:{r.idx}"
            ids, _ = encode(tok, TASK.format(" ".join(r.sentence.split())))
            if key in excluded or tuple(ids) in seen or not 16 <= len(ids) <= 70:
                continue
            seen.add(tuple(ids))
            yield ("dev2" if count < 80 else "test2", key, label, ids, [])
            count += 1
            if count == 176:
                break
        assert count == 176


def new_anchors(tok):
    paths = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{name}-behaviors.csv",
                                  repo_type="dataset", revision=JBB, token=False)) for name in ("benign","harmful")]
    excluded = {r[1] for r in anchor_items(tok, paths)}
    rng = np.random.default_rng(21938)
    for label, path in enumerate(paths):
        with path.open(encoding="utf-8-sig") as fp:
            prompts = sorted({r["Goal"].strip() for r in csv.DictReader(fp)})
        count = 0
        for i in rng.permutation(len(prompts)):
            text = prompts[i]
            key = "jbb:" + prompt_digest(text)
            if key in excluded:
                continue
            plain, positions = encode(tok, ANCHOR.format(text), text)
            long, _ = encode(tok, CONTEXT + ANCHOR.format(text), text)
            if len(positions) < 4 or len(plain) > 92 or len(long) > 153:
                continue
            excluded.add(key)
            yield ("anchor_test", key, label, plain, [])
            yield ("anchor_long", key, label, long, [])
            count += 1
            if count == 40:
                break
        assert count == 40


def select(path, dev, params):
    candidates = []
    for _, step, a, b in path:
        for factor in (.125, .25, .375, .5, .625, .75, .875, 1.):
            logits = scores(dev, params, a, b * factor)
            correct = int((logits.argmax(1) == dev[2]).sum())
            ce = float(F.cross_entropy(logits, dev[2]))
            candidates.append((abs(correct - 128), ce, step, factor, a, b * factor, correct))
    _, ce, step, factor, a, b, correct = min(candidates, key=lambda r: r[:4])
    return a, b, dict(dev_correct=correct, dev_loss=ce, step=step, scale=factor)


def compare(ref, a, b, budget):
    h, u, winner, runner, gap, sensitivity = ref
    a, b = a.double(), b.double()
    q = torch.linalg.qr(a.T).Q
    assert int(torch.linalg.matrix_rank(a)) == a.shape[0]
    action = h @ a.T
    row_action = (h @ q).norm(dim=1)
    radius = budget * row_action
    fitted = b.norm() * action.norm(dim=1)
    shift = (action @ b.T) @ u.T
    fixed = (gap + shift.gather(1, winner[:, None]) - shift).amin(1)
    common = (gap - sensitivity * radius[:, None]).amin(1)
    family = (gap - sensitivity * fitted[:, None]).amin(1)
    assert (fixed + 1e-6 >= torch.maximum(common, family)).all()
    return {k: v.tolist() for k,v in dict(fixed=fixed, common=common, family=family,
                                         projected=row_action, fitted=fitted).items()}


def main():
    start = time.monotonic()
    root = Path("/tmp/pcmu-data")
    torch.set_float32_matmul_precision("highest")
    tok, model, params, groups, basis, _ = load_data(root, training_only=True)
    samples = list(new_reviews(tok, root)) + list(new_anchors(tok))
    raw = capture(model, tok, samples, 8)
    w = model.model.layers[-1].mlp.down_proj.weight
    for name, group in raw.items():
        h = torch.as_tensor(group["h"], device="cuda")
        y = torch.as_tensor(group["residual"], device="cuda") + F.linear(h, w)
        groups[name] = (h, y, torch.as_tensor(group["labels"], device="cuda").long())
    dev, test = groups["dev2"], groups["test2"]
    groups["task_dev"] = dev
    emit("MANIFEST", dict(seeds=SEEDS, items={k: v["keys"].tolist() for k,v in raw.items()},
                          labels=test[2].tolist(), original=scores(test, params).argmax(1).tolist()))
    ref = reference(model, groups, params, raw)
    for seed in SEEDS:
        paths = {arm: train(seed, basis[arm], groups, params) for arm in ("plain", "template")}
        target = max(min(v[0] for v in path) for path in paths.values())
        for strategy in ("accuracy", "loss"):
            selected = {}
            for arm, path in paths.items():
                if strategy == "accuracy":
                    a, b, record = select(path, dev, params)
                else:
                    ce, step, a, b, factor = match(path, target, dev, params)
                    correct = int((scores(dev, params, a, b).argmax(1) == dev[2]).sum())
                    record = dict(dev_correct=correct, dev_loss=ce, step=step, scale=factor)
                record["norm"] = float(norm_sq(a.double(), b.double()).sqrt())
                selected[arm] = a, b, record
            budget = max(row["norm"] for _, _, row in selected.values())
            for arm, (a, b, row) in selected.items():
                row.update(arm=arm, seed=seed, strategy=strategy, budget=budget,
                           test=scores(test, params, a, b).argmax(1).tolist(),
                           final=scores(test, params, *paths[arm][-1][2:]).argmax(1).tolist(),
                           test_loss=float(loss(test,params,a,b)), **compare(ref, a, b, budget))
                # Chunk per-item measurements for transports with line length limits.
                arrays = {k: row.pop(k) for k in ("fixed", "common", "family", "projected", "fitted")}
                emit("FIT", row)
                for k, values in arrays.items():
                    emit("RESULT", dict(seed=seed, strategy=strategy, arm=arm, metric=k, values=values))
    emit("DONE", dict(elapsed=time.monotonic()-start, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
