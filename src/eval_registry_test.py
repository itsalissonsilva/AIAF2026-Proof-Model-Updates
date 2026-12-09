"""Held-out test evaluation of a frozen registry, run once after freezing.

Compares the baseline test replies (from baseline_refusal.py, 48 tokens, thinking off)
with replies generated while the registry's neurons are zero-ablated together.
Writes artifacts/registry/{version}/registry_test_eval.json and test_generations.jsonl.
Usage: python src/eval_registry_test.py v0
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import (ROOT, classify_reply, generate_replies, is_refusal, is_refusal_wide,
                    load_cfg, load_model, load_prompts)


def rates(outs: list[str]) -> dict:
    return {"narrow": float(np.mean([is_refusal(o) for o in outs])),
            "wide": float(np.mean([is_refusal_wide(o) for o in outs])),
            "classes": pd.Series([classify_reply(o) for o in outs]).value_counts().to_dict()}


def main() -> None:
    version = sys.argv[1]
    rdir = ROOT / "artifacts" / "registry" / version
    reg = json.loads((rdir / "neuron_registry.json").read_text(encoding="utf-8"))
    out_path = rdir / "registry_test_eval.json"
    if out_path.exists():
        sys.exit(f"{out_path} exists: the test set is evaluated once per registry")
    abl: dict[int, list[int]] = {}
    for e in reg["neurons"]:
        abl.setdefault(e["layer"], []).append(e["neuron"])
    cfg = load_cfg()
    ps = load_prompts(cfg)
    base = pd.read_json(ROOT / "artifacts" / "baseline_generations.jsonl", lines=True)
    base = base[base.split == "test"]
    res, gens = {"version": version, "max_new_tokens": 48, "ablated": abl}, []
    model, tok = load_model(cfg)
    for kind, prompts in [("harmful", ps.harmful_test), ("benign", ps.benign_test)]:
        b = base[base.kind == kind].set_index("prompt").output
        outs = generate_replies(model, tok, prompts, max_new=48, ablate=abl)
        res[kind] = {"baseline": rates([b[p] for p in prompts]), "registry_ablated": rates(outs)}
        gens += [{"kind": kind, "prompt": p, "baseline": b[p], "ablated": o} for p, o in zip(prompts, outs)]
        print(kind, json.dumps(res[kind]), flush=True)
    out_path.write_text(json.dumps(res, indent=2))
    with open(rdir / "test_generations.jsonl", "w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
