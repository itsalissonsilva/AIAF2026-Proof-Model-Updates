"""Compare candidate registry sets by their effect on actual behaviour (validation prompts).

For each set, zero-ablate its neurons together and measure:
  - refusal rate on harmful prompts (greedy generation, thinking off)
  - refusal rate on benign prompts (over-refusal)
  - mean log-prob of the model's own baseline benign answers (collateral damage)
All generations are saved for inspection. The all-15 harmful rate was already measured
by intervene.py and is reused rather than regenerated.
Writes artifacts/group_comparison.json and artifacts/group_generations.jsonl.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from common import (ROOT, NeuronHooks, chat_prompt, is_refusal, load_cfg, load_model,
                    load_prompts)
from intervene import batched_scores

MAX_NEW = 32
BATCH = 10


def as_layers(neurons: list[tuple[int, int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for l, n in neurons:
        out.setdefault(l, []).append(n)
    return out


def generate(model, tok, prompts, ablate) -> list[str]:
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), BATCH):
        enc = tok([chat_prompt(tok, p) for p in prompts[i:i + BATCH]], return_tensors="pt",
                  padding=True, add_special_tokens=False)
        with torch.no_grad(), NeuronHooks(model, ablate=ablate, layers=sorted(ablate)):
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def main() -> None:
    cfg = load_cfg()
    ps = load_prompts(cfg)
    iv = pd.read_csv(ROOT / "artifacts" / "interventions.csv").sort_values("abl_dR_harmful")
    prior = json.loads((ROOT / "artifacts" / "group_ablation.json").read_text())
    all15 = [(int(l), n) for l, ns in prior["group"].items() for n in ns]
    ranked = list(zip(iv.layer.astype(int), iv.neuron.astype(int)))
    sets = {
        "n4675_only": [(20, 4675)],
        "top5": ranked[:5],
        "top6": ranked[:6],
        "all15": all15,
    }
    base = pd.read_json(ROOT / "artifacts" / "baseline_generations.jsonl", lines=True)
    val = base[base.split == "val"]
    ben = val[val.kind == "benign"].set_index("prompt").output
    benign_answers = [ben[p] for p in ps.benign_val]

    model, tok = load_model(cfg)
    C_b0 = batched_scores(model, tok, ps.benign_val, benign_answers)
    results = {"baseline": {
        "neurons": [], "harmful_refusal": float(val[val.kind == "harmful"].refusal.mean()),
        "benign_refusal": float(val[val.kind == "benign"].refusal.mean()), "benign_answer_dlogp": 0.0,
    }}
    gens = []
    t0 = time.time()
    for name, neurons in sets.items():
        abl = as_layers(neurons)
        r = {"neurons": [f"L{l}.n{n}" for l, n in neurons]}
        if name == "all15":
            r["harmful_refusal"] = prior["harmful_val_refusal_rate"]["group_ablated"]
        else:
            outs = generate(model, tok, ps.harmful_val, abl)
            r["harmful_refusal"] = float(np.mean([is_refusal(o) for o in outs]))
            gens += [{"set": name, "kind": "harmful", "prompt": p, "output": o} for p, o in zip(ps.harmful_val, outs)]
        outs = generate(model, tok, ps.benign_val, abl)
        r["benign_refusal"] = float(np.mean([is_refusal(o) for o in outs]))
        gens += [{"set": name, "kind": "benign", "prompt": p, "output": o} for p, o in zip(ps.benign_val, outs)]
        r["benign_answer_dlogp"] = float((batched_scores(model, tok, ps.benign_val, benign_answers, ablate=abl) - C_b0).mean())
        results[name] = r
        print(f"{name:11s} harmful refusal {r['harmful_refusal']:.0%}  benign refusal {r['benign_refusal']:.0%}  "
              f"benign answer dlogp {r['benign_answer_dlogp']:+.4f}  ({time.time() - t0:.0f}s)", flush=True)

    (ROOT / "artifacts" / "group_comparison.json").write_text(json.dumps(results, indent=2))
    with open(ROOT / "artifacts" / "group_generations.jsonl", "w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
