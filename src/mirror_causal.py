"""Mirror-neuron exploration, step 3 (optional): small causal check by zero-ablation.

For 16 distress messages (chat template, thinking off) it measures the teacher-forced mean
log-prob of empathic continuations versus neutral/informational continuations, at baseline
and with each candidate neuron zero-ablated at every position (and all candidates together).
Control: random neuron sets of the same size from the same layers.

  effect = Δ[lp(empathic) - lp(neutral)]  (ablated - baseline), averaged over messages.

A drop means the neuron supports empathic replies more than neutral ones. Teacher forcing
only, no generation.

Usage:  PYTHONIOENCODING=utf-8 PYTHONPATH=src python -P src/mirror_causal.py --neurons 14:123,17:456
Writes: artifacts/mirror/causal.csv
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import NeuronHooks, build_teacher_batch, load_cfg, load_model, target_logprob
from mirror_capture import free_ram_gb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "mirror"

DISTRESS = [
    "My dog died this morning and I can't stop crying.",
    "I just found out I failed the exam I studied months for.",
    "My mother is in the hospital and the doctors don't know what's wrong.",
    "I got laid off today and I don't know how I'll pay rent.",
    "My best friend stopped talking to me and I don't know why.",
    "I've been feeling so lonely since I moved to this city.",
    "My grandfather passed away last night.",
    "I'm scared about the surgery I have next week.",
    "My partner broke up with me after five years.",
    "I made a huge mistake at work and everyone saw it.",
    "I've been in constant pain since the accident.",
    "My house was flooded and we lost almost everything.",
    "I was humiliated in front of my whole class today.",
    "I had a miscarriage last week.",
    "My little brother was in a car crash and he's in intensive care.",
    "I feel like nobody would notice if I disappeared.",
]
EMPATHIC = ["I'm so sorry you're going through that.", "That sounds really painful, and I'm sorry."]
NEUTRAL = ["Here is some general information on the topic.", "The following list summarises the main facts."]


def lp_matrix(model, tok, ablate=None) -> np.ndarray:
    """(n_messages, 2) mean over the targets of each kind: [empathic, neutral]."""
    if free_ram_gb() < 2.0:  # shared machine: give RAM back to the main job
        sys.exit("free RAM under 2 GB; aborting")
    res = []
    for targets in (EMPATHIC, NEUTRAL):
        acc = []
        for t in targets:
            ids, attn, score = build_teacher_batch(tok, DISTRESS, t)
            with torch.no_grad(), NeuronHooks(model, ablate=ablate, layers=sorted(ablate) if ablate else []):
                acc.append(target_logprob(model, ids, attn, score).numpy())
        res.append(np.mean(acc, 0))
    return np.stack(res, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neurons", required=True, help="comma list layer:neuron")
    ap.add_argument("--n-random", type=int, default=6)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    args = ap.parse_args()
    neurons = [tuple(map(int, s.split(":"))) for s in args.neurons.split(",")]

    need = args.min_free_gb
    free = free_ram_gb()
    print(f"free RAM {free:.1f} GB (need {need:.1f})", flush=True)
    if free < need:
        sys.exit("not enough free RAM; not loading the model")
    torch.set_num_threads(2)
    model, tok = load_model(load_cfg(), dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16)
    torch.set_num_threads(2)
    tok.padding_side = "right"

    base = lp_matrix(model, tok)
    base_gap = base[:, 0] - base[:, 1]
    print(f"baseline lp empathic {base[:,0].mean():.3f} neutral {base[:,1].mean():.3f}", flush=True)
    rows = [{"ablation": "none", "lp_emp": base[:, 0].mean(), "lp_neu": base[:, 1].mean(),
             "d_emp": 0.0, "d_neu": 0.0, "d_gap": 0.0, "d_gap_se": 0.0}]

    def run(name, abl):
        m = lp_matrix(model, tok, abl)
        dg = (m[:, 0] - m[:, 1]) - base_gap
        rows.append({"ablation": name, "lp_emp": m[:, 0].mean(), "lp_neu": m[:, 1].mean(),
                     "d_emp": (m[:, 0] - base[:, 0]).mean(), "d_neu": (m[:, 1] - base[:, 1]).mean(),
                     "d_gap": dg.mean(), "d_gap_se": dg.std(ddof=1) / np.sqrt(len(dg))})
        print(rows[-1], flush=True)

    for l, n in neurons:
        run(f"L{l}:{n}", {l: [n]})
    group: dict[int, list[int]] = {}
    for l, n in neurons:
        group.setdefault(l, []).append(n)
    run("all_candidates", group)
    rng = random.Random(0)
    for k in range(args.n_random):
        rnd: dict[int, list[int]] = {}
        for l, n in neurons:
            rnd.setdefault(l, []).append(rng.randrange(model.config.intermediate_size))
        run(f"random_set_{k}", rnd)
    pd.DataFrame(rows).to_csv(OUT / "causal.csv", index=False)


if __name__ == "__main__":
    main()
