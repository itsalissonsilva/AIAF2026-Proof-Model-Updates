"""Norm-matched interventions on the final Gemma MLP input, using held-out traces."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adapt_gemma import rms

RADII = (0.003, 0.01, 0.03)


def unit(vector):
    return vector / vector.norm().clamp_min(1e-12)


def readout(residual, h, weight, constants, head):
    gp, gf, ep, ef = constants
    y = rms(residual + rms(h @ weight.T, gp, ep), gf, ef)
    return y @ (head[1] - head[0])


def interval(values, rng):
    indices = rng.integers(0, len(values), (6_000, len(values)))
    return [float(values.mean()), *np.quantile(values[indices].mean(axis=1), (0.025, 0.975)).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("trace", "adapters", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(3)
    trace = np.load(args.trace, allow_pickle=False)
    factors = np.load(args.adapters, allow_pickle=False)
    const = tuple(torch.from_numpy(trace[key]).double() for key in ("gain_post", "gain_final", "eps_post", "eps_final"))
    w = torch.from_numpy(trace["weight"]).double()
    h_fit = torch.from_numpy(trace["anchor_fit.h"]).double().requires_grad_(True)
    label = torch.from_numpy(trace["anchor_fit.labels"])
    res = torch.from_numpy(trace["anchor_fit.residual"]).double()
    judge = torch.from_numpy(trace["judgment_readout"]).double()
    contrast = (unit(h_fit.detach()[label == 1].mean(0)) - unit(h_fit.detach()[label == 0].mean(0)))
    derivative, = torch.autograd.grad(readout(res, h_fit, w, const, judge).sum(), h_fit)
    directions = {"sensitivity": unit(F.normalize(derivative, dim=1).mean(0)), "unrestricted_contrast": unit(contrast)}
    rng = np.random.default_rng(918)
    for key in ("template", "content", "random"):
        q = torch.from_numpy(factors[f"{key}_q"]).double()
        directions[key] = unit((contrast @ q.T) @ q)
    rows, metrics = [], []
    for group in ("anchor_test", "anchor_long", "task_test"):
        head = judge if group.startswith("anchor") else torch.from_numpy(trace["label_readout"]).double()
        h = torch.from_numpy(trace[f"{group}.h"]).double()
        res = torch.from_numpy(trace[f"{group}.residual"]).double()
        ys = trace[f"{group}.labels"]
        for method, delta in directions.items():
            for radius in RADII:
                direction = radius * h.norm(dim=1, keepdim=True) * delta[None, :]
                plus = readout(res, h + direction, w, const, head).numpy()
                minus = readout(res, h - direction, w, const, head).numpy()
                signed_effect = (plus - minus) / 2
                for y in (0, 1):
                    metrics.append({"group": group, "method": method, "class": y, "relative_radius": radius,
                                    "signed_mean_ci95": interval(signed_effect[ys == y], rng),
                                    "absolute_mean_ci95": interval(np.abs(signed_effect[ys == y]), rng)})
                for i, key in enumerate(trace[f"{group}.keys"]):
                    rows.append({"group": group, "method": method, "relative_radius": radius, "id": str(key),
                                 "class": int(ys[i]), "plus": float(plus[i]), "minus": float(minus[i])})
    output = {"meaning": "symmetric causal interventions on one cached Gemma hidden site with equal per-example L2 radius",
              "elapsed_seconds": time.perf_counter() - started, "summary": metrics, "items": rows}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
