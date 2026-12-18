"""Replay the second Qwen panel using exact Gram actions and all vocabulary rows."""
from fractions import Fraction
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from capture_gemma import capture
from certify_gemma import exact_grid
from qwen_followup import load_data, train, emit, scores
from replicate import new_reviews, new_anchors, SEEDS, select
from integer_vocab import thresholds, digest, RADIUS_BITS


def inverse(matrix):
    """Exact elimination on the 4 by 4 input-factor Gram matrix."""
    n = len(matrix)
    rows = [[Fraction(int(x)) for x in v] + [Fraction(i == j) for j in range(n)]
            for i, v in enumerate(matrix)]
    for i in range(n):
        pivot = rows[i][i]
        if pivot <= 0:
            raise ValueError("Expected a full row rank factor with positive definite Gram matrix")
        rows[i] = [x / pivot for x in rows[i]]
        for k in range(n):
            if i != k:
                rows[k] = [x - rows[k][i] * y for x,y in zip(rows[k],rows[i],strict=True)]
    return np.array([r[n:] for r in rows], dtype=object)


def effect(a, b, h, hs):
    ai, sa = exact_grid(a.cpu().numpy())
    bi, sb = exact_grid(b.cpu().numpy())
    gram = ai @ ai.T
    norm2 = Fraction(int((gram * (bi.T @ bi)).sum()), 1 << (2*(sa+sb)))
    coordinates = h @ ai.T
    projected = ((coordinates @ inverse(gram)) * coordinates).sum(1)
    assert all(Fraction(0) <= x <= t for x,t in zip(projected,(h*h).sum(1),strict=True))
    return norm2, [x / (1 << (2*hs)) for x in projected]


def ceil_radius(q):
    scaled = q * (1 << (2*RADIUS_BITS))
    root = math.isqrt(scaled.numerator // scaled.denominator)
    return root + int(root*root < scaled)


def main():
    start = time.monotonic()
    root = Path("/tmp/pcmu-data")
    torch.set_float32_matmul_precision("highest")
    tok, model, params, groups, basis, _ = load_data(root, training_only=True)
    items = list(new_reviews(tok, root)) + list(new_anchors(tok))
    raw = capture(model, tok, items, 8)
    for name, group in raw.items():
        h = torch.as_tensor(group["h"], device="cuda")
        y = torch.as_tensor(group["residual"], device="cuda") + F.linear(h, model.model.layers[-1].mlp.down_proj.weight)
        groups[name] = (h, y, torch.as_tensor(group["labels"], device="cuda").long())
    groups["task_dev"] = groups["dev2"]
    names = ("anchor_test", "anchor_long")
    h = torch.cat([groups[k][0] for k in names])
    y = torch.cat([groups[k][1] for k in names])
    emit("MANIFEST", dict(items=raw["anchor_test"]["keys"].tolist(), h_hash=digest(h), seeds=SEEDS))
    radius = thresholds(model, y, params[0])
    hi, hs = exact_grid(h.cpu().numpy())
    for seed in SEEDS:
        values = {}
        for arm in ("plain", "template"):
            path = train(seed, basis[arm], groups, params)
            a,b,meta = select(path, groups["dev2"], params)
            norm, projections = effect(a, b, hi, hs)
            meta.update(test=scores(groups["test2"],params,a,b).argmax(1).tolist(),
                        norm2=str(norm), hash_A=digest(a), hash_B=digest(b))
            values[arm] = norm, projections, meta
        budget = max(v[0] for v in values.values())
        for arm, (_, projections, meta) in values.items():
            upper = [ceil_radius(budget * v) for v in projections]
            emit("FIT", dict(seed=seed, arm=arm, **meta, radius_ceiling=upper,
                             positive=[x < y for x,y in zip(upper,radius,strict=True)]))
    emit("DONE", dict(elapsed=time.monotonic()-start, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
