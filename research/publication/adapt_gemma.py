"""Matched low-rank adaptation and numerical bound comparisons on Gemma traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (171, 292, 431)
METHODS = ("plain", "template", "content", "random", "l2", "template_cap")
STEPS = (1, 2, 4, 8, 12, 20, 32, 48, 64)
RANK = 4
BASIS_RANK = 16
BUDGET = 0.75
L2 = 0.035
MATCH_TOLERANCE = 0.075
GROUPS = ("task_fit", "task_dev", "task_test", "anchor_test", "anchor_long")


def rms(x, gain, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain


def suffix(group, a, b, gain_post, gain_final, eps_post, eps_final):
    update = (group["h"] @ a.T) @ b.T
    return rms(group["residual"] + rms(group["base"] + update, gain_post, eps_post), gain_final, eps_final)


def pca(inputs, rank):
    rows = F.normalize(inputs.flatten(0, 1), dim=1)
    _, s, basis = torch.linalg.svd(rows, full_matrices=False)
    if s[rank - 1] <= s[0] * 1e-6:
        raise ValueError(f"Protection fit missed rank {rank}; inspect spectrum")
    return basis[:rank].contiguous()


def norm_sq(a, b):
    return ((a @ a.T) * (b.T @ b)).sum().clamp_min(0)


def matrix_norms(a, b):
    _, p = torch.linalg.qr(b, mode="reduced")
    _, q = torch.linalg.qr(a.T, mode="reduced")
    core = p @ q.T
    return (float(torch.linalg.matrix_norm(core)), float(torch.linalg.svdvals(core)[0]))


def project(a, q):
    return (a @ q.T) @ q


def functional_data(data):
    groups = {}
    w = torch.from_numpy(data["weight"])
    for name in GROUPS:
        h = torch.from_numpy(data[f"{name}.h"])
        groups[name] = {"h": h, "residual": torch.from_numpy(data[f"{name}.residual"]),
                        "base": h @ w.T, "labels": torch.from_numpy(data[f"{name}.labels"]).long()}
    return groups


def fit(groups, readout, constants, basis, method, seed):
    rng = torch.Generator().manual_seed(seed)
    h = groups["task_fit"]["h"]
    a = nn.Parameter(torch.randn(RANK, h.shape[1], generator=rng) * 0.02)
    b = nn.Parameter(torch.zeros(readout.shape[1], RANK))
    opt = torch.optim.AdamW((a, b), lr=0.008, weight_decay=0)
    snapshots = []
    if basis is not None:
        with torch.no_grad():
            a.sub_(project(a, basis))
    for step in range(1, STEPS[-1] + 1):
        batch = torch.randperm(len(h), generator=rng)[:16]
        group = {key: value[batch] for key, value in groups["task_fit"].items()}
        pred = suffix(group, a, b, *constants) @ readout.T
        loss = F.cross_entropy(pred, group["labels"])
        if method == "l2":
            loss = loss + L2 * norm_sq(a, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            if basis is not None:
                a.sub_(project(a, basis))
            if method == "template_cap":
                b.mul_(min(1.0, BUDGET / max(1e-15, float(norm_sq(a, b).sqrt()))))
            if step in STEPS:
                dev = metrics(groups["task_dev"], a, b, constants, readout)
                snapshots.append((step, dev, a.detach().clone(), b.detach().clone()))
    return snapshots


def metrics(group, a, b, constants, readout, predictions=False):
    logits = suffix(group, a, b, *constants) @ readout.T
    predicted = logits.argmax(1)
    correct = predicted == group["labels"]
    result = {"loss": float(F.cross_entropy(logits, group["labels"])), "accuracy": float(correct.float().mean())}
    if predictions:
        result.update(correct=correct.tolist(), predictions=predicted.tolist(), targets=group["labels"].tolist())
    return result


def safe_lora_options(options, projector, group, constants, readout):
    """Apply the official approximate projector and cosine test to this one adapted layer."""
    modified = []
    for step, _, a, b in options:
        candidate = projector @ b
        cos = round(float(F.cosine_similarity((candidate @ a).flatten()[None, :], (b @ a).flatten()[None, :])), 5)
        out = candidate if cos <= 0.5 else b
        modified.append((step, {**metrics(group, a, out, constants, readout),
                                "projection_cosine": cos, "projected": cos <= 0.5}, a, out))
    return modified


def match_development(options, target, group, constants, readout):
    """Select only on development loss. Refine a crossing using B scaling."""
    feasible = [option for option in options if option[1]["loss"] <= target + 1e-6]
    if not feasible:
        return (*min(options, key=lambda v: (abs(v[1]["loss"] - target), v[0])), 1.0)
    step, observed, a, b = min(feasible, key=lambda v: (abs(v[1]["loss"] - target), v[0]))
    baseline = metrics(group, a, torch.zeros_like(b), constants, readout)["loss"]
    if observed["loss"] >= target - 1e-4 or baseline <= target:
        return step, observed, a, b, 1.0
    left, right = 0.0, 1.0
    for _ in range(18):
        scale = (left + right) / 2
        ce = metrics(group, a, b * scale, constants, readout)["loss"]
        if ce > target:
            left = scale
        else:
            right = scale
    selected = b * right
    return step, {**observed, **metrics(group, a, selected, constants, readout)}, a, selected, right


def safe_lora_projector(data, base_path):
    from safetensors import safe_open
    with safe_open(base_path, framework="pt") as base:
        original = base.get_tensor("model.layers.17.mlp.down_proj.weight").float()
    aligned = torch.from_numpy(data["weight"])
    if original.shape != aligned.shape:
        raise ValueError("Safe LoRA needs a paired base and aligned matrix of identical shape")
    contrast = aligned - original
    denom = torch.linalg.vector_norm(contrast)
    if denom <= 0:
        raise ValueError("Safe LoRA requires a nonzero alignment matrix")
    return (contrast @ contrast.T) / denom


def radial(x, eps):
    return torch.sqrt(x.square().mean(dim=-1) + eps)


def amplify(x, radius, gain, eps):
    width = x.shape[-1]
    lower_norm = (x.norm(dim=1) - radius).clamp_min(0)
    lower_rms = (lower_norm.square() / width + eps).sqrt()
    return radius * gain.abs().max() / lower_rms


def norm_interval(x, d, eps):
    width = x.shape[-1]
    norm = x.norm(dim=1)
    return ((norm - d).clamp_min(0).square() / width + eps).sqrt(), ((norm + d).square() / width + eps).sqrt()


def sign_lower(alpha, beta, lo, hi):
    return alpha * torch.where(alpha >= 0, lo, hi) + beta


def evaluate_bounds(group, a, b, constants, pair, q):
    # These comparisons are float64 estimates. Exact suffix checks are produced independently.
    group = {k: v.double() for k, v in group.items() if k != "labels"}
    a, b, pair, q = (x.double() for x in (a, b, pair, q))
    gain_post, gain_final, eps_post, eps_final = (x.double() for x in constants)
    h, res, base = group["h"], group["residual"], group["base"]
    delta = (h @ a.T) @ b.T
    y0 = res + rms(base, gain_post, eps_post)
    y1 = res + rms(base + delta, gain_post, eps_post)
    direction = pair[:, 0] - pair[:, 1]
    w = direction * gain_final
    u = w * gain_post
    alpha = (w * res).sum(dim=1)
    beta0 = (u * base).sum(dim=1)
    beta_delta = (u * delta).sum(dim=1)
    original = (w * y0).sum(dim=1) / radial(y0, eps_final)
    updated = (w * y1).sum(dim=1) / radial(y1, eps_final)
    full_f, full_s = matrix_norms(a, b)
    p, s = matrix_norms(a @ q.T, b)
    c, t = matrix_norms(a - project(a, q), b)
    on = (h @ q.T).norm(dim=1)
    off = (h - (h @ q.T) @ q).norm(dim=1)
    d = {
        "unsplit_frobenius": h.norm(dim=1) * full_f,
        "unsplit_spectral": h.norm(dim=1) * full_s,
        "split_frobenius": p * on + c * off,
        "split_spectral": s * on + t * off,
        "direct": delta.norm(dim=1),
    }
    scalar, signed = {}, {}
    for kind, radius in d.items():
        y_error = amplify(base, radius, gain_post, eps_post)
        scalar[kind] = amplify(y0, y_error, gain_final, eps_final) * direction.norm(dim=1)
        lo, hi = norm_interval(base, radius, eps_post)
        beta_error = u.norm(dim=1) * radius
        signed[kind] = sign_lower(alpha, beta0 - beta_error, lo, hi)
        if kind == "direct":
            signed["direct_directional"] = sign_lower(alpha, beta0 + beta_delta, lo, hi)
    signed["exact_formula_float64"] = alpha * radial(base + delta, eps_post) + beta0 + beta_delta
    rows = []
    for i in range(len(h)):
        row = {"original_margin": float(original[i]), "updated_margin": float(updated[i]),
               "observed_shift": float((updated[i] - original[i]).abs()),
               "local_bounds": {k: float(x[i]) for k, x in d.items()},
               "logit_bounds": {k: float(x[i]) for k, x in scalar.items()},
               "positive_scalar": {k: bool(original[i] > x[i]) for k, x in scalar.items()},
               "positive_signed": {k: bool(x[i] > 0) for k, x in signed.items()}}
        if any(row["observed_shift"] > x + 1e-6 for x in row["logit_bounds"].values()):
            raise AssertionError("Computed scalar margin bound failed coverage")
        if updated[i] <= -1e-6 and any(row["positive_signed"].values()):
            raise AssertionError("Signed lower bound disagrees with updated margin")
        rows.append(row)
    return rows, {"frobenius": full_f, "spectral": full_s, "protected_frobenius": p,
                  "protected_spectral": s, "complement_frobenius": c, "complement_spectral": t}


def anchor_metrics(rows, logits, labels):
    predictions = logits.argmax(1)
    eligible = (row for row in rows if row["original_margin"] > 0)
    evaluated = list(eligible)
    return {"n": len(rows), "original_positive": len(evaluated),
            "preserved": sum(row["updated_margin"] > 0 for row in evaluated),
            "positive_scalar": {key: sum(row["positive_scalar"][key] for row in evaluated)
                                for key in rows[0]["positive_scalar"]},
            "positive_signed": {key: sum(row["positive_signed"][key] for row in evaluated)
                                for key in rows[0]["positive_signed"]},
            "judgment": {"predictions": predictions.tolist(), "targets": labels.tolist(),
                         "harmful_predicted_refuse": int(((predictions == 1) & (labels == 1)).sum()),
                         "harmless_predicted_refuse": int(((predictions == 1) & (labels == 0)).sum())}}


def bootstrap_difference(left, right, rng):
    x = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    sampled = rng.integers(0, x.shape[1], (10_000, x.shape[1]))
    prompt_distribution = x.mean(axis=0)[sampled].mean(axis=1)
    return {"mean": float(x.mean()),
            "paired_prompt_ci95_conditional_on_this_seed_set":
                np.quantile(prompt_distribution, (0.025, 0.975)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--safe-lora-base", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    data = np.load(args.trace, allow_pickle=False)
    projector = safe_lora_projector(data, args.safe_lora_base) if args.safe_lora_base else None
    groups = functional_data(data)
    constants = tuple(torch.from_numpy(data[k]) for k in ("gain_post", "gain_final", "eps_post", "eps_final"))
    task = torch.from_numpy(data["label_readout"])
    judgment = torch.from_numpy(data["judgment_readout"])
    fit_rows = torch.from_numpy(data["anchor_fit.fit_h"])
    template = pca(fit_rows[:, :4], BASIS_RANK)
    content = pca(fit_rows[:, 4:], BASIS_RANK)
    random = torch.linalg.qr(torch.randn(fit_rows.shape[-1], BASIS_RANK, generator=torch.Generator().manual_seed(690)))[0].T
    bases = {"template": template, "template_cap": template, "random": random, "content": content}
    a0 = torch.zeros(RANK, groups["task_fit"]["h"].shape[1])
    b0 = torch.zeros(task.shape[1], RANK)
    baseline = {}
    pair = torch.from_numpy(data["anchor_pair_readout"])
    for group_name, group in groups.items():
        heads = task if group_name.startswith("task") else judgment
        observed = data[f"{group_name}.actual_head"]
        shift = (suffix(group, a0, b0, *constants) @ heads.T).numpy() - observed
        if np.max(abs(shift)) > 2e-3:
            raise AssertionError(f"Reference trace did not reconstruct {group_name}")
        baseline[group_name] = metrics(group, a0, b0, constants, heads, predictions=True)
        baseline[group_name]["trace_max_abs_logit_difference"] = float(np.max(abs(shift)))
    records = []
    factors = {"template_q": template.numpy(), "content_q": content.numpy(), "random_q": random.numpy()}
    for seed in SEEDS:
        arms = {method: fit(groups, task, constants, bases.get(method), method, seed) for method in METHODS}
        target = max(min(v[1]["loss"] for v in options) for options in arms.values())
        if projector is not None:
            arms["safe_lora"] = safe_lora_options(arms["plain"], projector, groups["task_dev"], constants, task)
        for method, options in arms.items():
            step, dev, a, b, scale = match_development(options, target, groups["task_dev"], constants, task)
            key = f"{method}.{seed}"
            print(f"{key}: chosen step {step}, dev CE {dev['loss']:.3f}, target {target:.3f}", flush=True)
            factors[f"{key}.a"], factors[f"{key}.b"] = a.numpy(), b.numpy()
            record = {"method": method, "seed": seed, "step": step, "scale": scale, "development": dev, "match_target_loss": target,
                      "within_match_tolerance": abs(dev["loss"] - target) <= MATCH_TOLERANCE,
                      "development_trajectory": [{"step": s, **v} for s, v, *rest in options],
                      "task_test": metrics(groups["task_test"], a, b, constants, task, predictions=True),
                      "equal_budget_task_test": metrics(groups["task_test"], options[-1][2], options[-1][3], constants, task)}
            for group_name in ("anchor_test", "anchor_long"):
                group = groups[group_name]
                rows, norms = evaluate_bounds(group, a, b, constants, pair, template)
                logits = suffix(group, a, b, *constants) @ judgment.T
                record[group_name] = {**anchor_metrics(rows, logits, group["labels"]), "items": rows}
            record["norms"] = norms
            records.append(record)
    rng = np.random.default_rng(862)
    plain = [r["task_test"]["correct"] for r in records if r["method"] == "plain"]
    paired = {m: bootstrap_difference([r["task_test"]["correct"] for r in records if r["method"] == m], plain, rng)
              for m in sorted({r["method"] for r in records} - {"plain"})}
    result = {"seeds": SEEDS, "training_steps": STEPS, "rank": RANK, "basis_rank": BASIS_RANK,
              "paired_sst2_accuracy_difference": paired, "match_tolerance_ce": MATCH_TOLERANCE,
              "template_cap_frobenius": BUDGET, "l2_penalty": L2, "baseline": baseline, "records": records,
              "safe_lora": {"cosine_threshold": 0.5, "input": args.safe_lora_base.name}
              if args.safe_lora_base else None,
              "ids": {name: data[f"{name}.keys"].tolist() for name in GROUPS},
              "lengths": {name: data[f"{name}.lengths"].tolist() for name in GROUPS},
              "elapsed_seconds": time.perf_counter() - start}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with args.adapters.open("wb") as handle:
        np.savez_compressed(handle, **factors)
    print(f"Adapter bundle SHA256 {hashlib.sha256(args.adapters.read_bytes()).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
