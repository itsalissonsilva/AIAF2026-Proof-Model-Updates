"""Replicate the conditional fixed-pair certificate on Qwen3-1.7B."""
from __future__ import annotations

import json
import time
from fractions import Fraction as Fraction
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapt_gemma import pca, rms
from capture_gemma import anchor_items, capture, one_token, task_items
from certify_gemma import dot, exact_grid, rational_vector, sqrt_bounds, sq, vector, witness
from cloud_gemma import JBB, SST_REVISION, fetch_public
from huggingface_hub import hf_hub_download

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEEDS = (171, 292, 431)


def main():
    start = time.monotonic()
    torch.set_float32_matmul_precision("high")
    cache = Path("/tmp/pcmu-data")
    cache.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        file = f"sst2-{split}.parquet"
        fetch_public(f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{SST_REVISION}/default/{file}", cache / file)
    jbb = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{x}-behaviors.csv",
                               repo_type="dataset", revision=JBB, token=False)) for x in ("benign", "harmful")]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.float32, attn_implementation="sdpa",
    ).to("cuda").eval()
    model.requires_grad_(False)
    traces = capture(model, tok, task_items(tok, cache) + anchor_items(tok, jbb), 8)
    w = model.model.layers[-1].mlp.down_proj.weight.detach()
    gain = model.model.norm.weight.detach()
    eps = model.model.norm.variance_epsilon
    head = model.lm_head.weight[[one_token(tok, "B"), one_token(tok, "A")]].detach()
    normalized_anchor = torch.tensor(traces["anchor_test"]["hidden"], device="cuda")
    pairs = (normalized_anchor @ model.lm_head.weight.T).topk(2, dim=1).indices
    readout = model.lm_head.weight[pairs].detach()
    norm_direction = readout[:, 0] - readout[:, 1]
    alpha = norm_direction * gain
    batches = {}
    for name, part in traces.items():
        h = torch.tensor(part["h"], device="cuda")
        r = torch.tensor(part["residual"], device="cuda")
        y = r + F.linear(h, w)
        target = torch.tensor(part["labels"], device="cuda").long()
        batches[name] = (h, y, target)
        base = rms(y, gain, eps)
        if name == "task_test":
            observed = torch.tensor(part["hidden"], device="cuda") @ head.T
            if float(((base @ head.T) - observed).abs().max()) > 0.05:
                raise ValueError("Qwen suffix did not reconstruct the model")
            print("QBASE " + json.dumps({"task_acc": float(((base @ head.T).argmax(1) == target).float().mean()),
                                         "model_revision": REV, "seed_set": SEEDS}), flush=True)
    q = pca(torch.tensor(traces["anchor_fit"]["fit_h"][:, :4], device="cuda"), 16)
    h_fit, y_fit, labels = batches["task_fit"]
    h_test, y_test, test_labels = batches["task_test"]
    h_anchor, y_anchor, anchor_labels = batches["anchor_test"]
    # A small explicit exact audit on four fixed pairs, with independent dyadic arithmetic.
    exact_samples = []
    w_grid, ws = exact_grid(w.detach().cpu().numpy())
    for i in range(4):
        h_exact, hs = exact_grid(traces["anchor_test"]["h"][i])
        v = rational_vector(w_grid @ h_exact, ws + hs)
        res = vector(traces["anchor_test"]["residual"][i])
        g = vector(gain.cpu().numpy())
        pair = [vector(z) for z in readout[i].cpu().numpy()]
        u = [(l - r) * scale for l, r, scale in zip(*pair, g, strict=True)]
        base_sign = dot(u, [x + y for x, y in zip(v, res, strict=True)])
        exact_samples.append((h_exact, hs, u, base_sign))
    for seed in SEEDS:
        for method in ("plain", "template"):
            generator = torch.Generator().manual_seed(seed)
            a = torch.nn.Parameter((torch.randn(4, h_fit.shape[1], generator=generator) * 0.02).cuda())
            b = torch.nn.Parameter(torch.zeros((y_fit.shape[1], 4), device="cuda"))
            opt = torch.optim.AdamW([a, b], lr=0.006, weight_decay=0)
            if method == "template":
                with torch.no_grad(): a.sub_((a @ q.T) @ q)
            for _ in range(24):
                idx = torch.randperm(len(h_fit), generator=generator)[:16].cuda()
                loss = F.cross_entropy(rms(y_fit[idx] + F.linear(F.linear(h_fit[idx], a), b), gain, eps) @ head.T, labels[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if method == "template":
                    with torch.no_grad(): a.sub_((a @ q.T) @ q)
            with torch.no_grad():
                logits = rms(y_test + F.linear(F.linear(h_test, a), b), gain, eps) @ head.T
                base_margin = (rms(y_anchor, gain, eps) * norm_direction).sum(1)
                moved_margin = (rms(y_anchor + F.linear(F.linear(h_anchor, a), b), gain, eps) * norm_direction).sum(1)
                eligible = base_margin > 0
                a_leg, ash = exact_grid(a.cpu().numpy())
                b_leg, bsh = exact_grid(b.cpu().numpy())
                radius_b = sqrt_bounds(sq(rational_vector(b_leg.flatten(), bsh)))[1]
                fixed, family = 0, 0
                for i, (h, hs, u, m0) in enumerate(exact_samples):
                    product = a_leg @ h
                    u_change = dot(u, rational_vector(b_leg @ product, hs + ash + bsh))
                    mv = m0 + u_change
                    ball_loss = sqrt_bounds(sq(u))[1] * radius_b * sqrt_bounds(sq(rational_vector(product, hs+ash)))[1]
                    # Here the final RMS denominator is positive and does not affect sign.
                    for name, target in (("fixed", mv), ("family", m0-ball_loss)):
                        if m0 > 0 and target > 0:
                            row = witness(f"qwen/{method}/{seed}/{i}/{name}", Fraction(0), target, Fraction(1), Fraction(1))
                            print("QWITNESS " + json.dumps(row, separators=(",", ":")), flush=True)
                            if name == "fixed": fixed += 1
                            else: family += 1
                result = {"method": method, "seed": seed, "test_accuracy": float((logits.argmax(1) == test_labels).float().mean()),
                          "test_loss": float(F.cross_entropy(logits, test_labels)), "original_positive": int(eligible.sum()),
                          "observed_preserved": int((eligible & (moved_margin > 0)).sum()), "exact_sample": 4,
                          "exact_original_positive": sum(x[3] > 0 for x in exact_samples),
                          "fixed_certified": fixed, "family_certified": family,
                          "median_absolute_margin_shift": float((moved_margin-base_margin).abs().median()),
                          "elapsed_seconds": time.monotonic() - start}
                print("QRESULT " + json.dumps(result,separators=(",", ":")), flush=True)
    print("QCOMPLETE " + json.dumps({"gpu": torch.cuda.get_device_name(), "runtime": time.monotonic() - start}), flush=True)


if __name__ == "__main__":
    main()
