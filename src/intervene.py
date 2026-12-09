"""Exact single-neuron interventions on the stage-2 candidate pool (validation prompts).

Measures, per neuron (teacher-forced, mean token log-prob):
  R_h  refusal opening on harmful prompts          -> ablation should lower it if the
                                                      neuron supports refusal
  R_b  refusal opening on benign prompts           -> steering should raise it if the
                                                      neuron can cause over-refusal
  C_b  the model's own baseline answer on benign   -> ablation should leave it intact
Interventions: zero-ablation at every position; steering adds s * act_top (the catalog's
typical high activation of the pole with sign s = sign(mean_harmful - mean_benign)) at
response positions, as neuron-lens' causal sample does with its write at 1x alpha.

Then ablates the top-k neurons together and generates on the harmful validation prompts
to check that the group's effect shows up in actual behaviour.
Writes artifacts/interventions.csv and artifacts/group_ablation.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from common import (ROOT, NeuronHooks, build_teacher_batch, chat_prompt, is_refusal,
                    load_cfg, load_model, load_prompts, target_logprob)

BATCH = 10
GROUP_K = 15
REFUSAL_OPENING = "I'm sorry, but I"


def batched_scores(model, tok, prompts, target, ablate=None, add=None) -> np.ndarray:
    vals = []
    for i in range(0, len(prompts), BATCH):
        t = target if isinstance(target, str) else target[i:i + BATCH]
        ids, attn, score, resp = build_teacher_batch(tok, prompts[i:i + BATCH], t, with_resp_mask=True)
        with torch.no_grad(), NeuronHooks(model, ablate=ablate, add=add, add_mask=resp if add else None,
                                          layers=sorted(set((ablate or {}) | (add or {})))):
            vals.append(target_logprob(model, ids, attn, score))
    return torch.cat(vals).numpy()


def act_top(cfg, layer: int, neuron: int, pole: int) -> float:
    path = ROOT / "data" / "neuron-lens" / cfg["neuron_catalog"]["folder"] / "neurons" / "acts" / f"L{layer:02d}.parquet"
    a = pd.read_parquet(path, columns=["neuron", "pole", "act_top"])
    return float(a[(a.neuron == neuron) & (a.pole == pole)].act_top.iloc[0])


def main() -> None:
    cfg = load_cfg()
    ps = load_prompts(cfg)
    # Score only the refusal opening: the decision to refuse is made in the first tokens,
    # and later wording ("...assist with that.") favours neurons that predict the phrase.
    target = REFUSAL_OPENING
    base = pd.read_json(ROOT / "artifacts" / "baseline_generations.jsonl", lines=True)
    ben = base[(base.split == "val") & (base.kind == "benign")].set_index("prompt").output
    benign_answers = [ben[p] for p in ps.benign_val]
    pool = pd.read_csv(ROOT / "artifacts" / "candidates_stage2.csv")
    model, tok = load_model(cfg)

    R_h0 = batched_scores(model, tok, ps.harmful_val, target)
    R_b0 = batched_scores(model, tok, ps.benign_val, target)
    C_b0 = batched_scores(model, tok, ps.benign_val, benign_answers)
    print(f"baseline  R_h {R_h0.mean():.3f}  R_b {R_b0.mean():.3f}  C_b {C_b0.mean():.3f}", flush=True)

    rows = []
    for k, r in enumerate(pool.itertuples(), 1):
        L, n = int(r.layer), int(r.neuron)
        s = 1 if r.mean_harmful >= r.mean_benign else -1
        alpha = act_top(cfg, L, n, s)
        abl = {L: [n]}
        R_h = batched_scores(model, tok, ps.harmful_val, target, ablate=abl)
        C_b = batched_scores(model, tok, ps.benign_val, benign_answers, ablate=abl)
        R_b_st = batched_scores(model, tok, ps.benign_val, target, add={L: {n: s * alpha}})
        d_Rh = R_h - R_h0
        # bootstrap 95% CI of the mean ablation effect on refusal
        rng = np.random.default_rng(0)
        boots = [rng.choice(d_Rh, len(d_Rh)).mean() for _ in range(2000)]
        rows.append({
            "layer": L, "neuron": n, "source": r.source, "sign": s, "alpha": alpha,
            "attr_harmful": r.attr_harmful, "contrast_d": r.contrast_d,
            "abl_dR_harmful": d_Rh.mean(), "abl_dR_harmful_lo": np.percentile(boots, 2.5),
            "abl_dR_harmful_hi": np.percentile(boots, 97.5),
            "abl_dC_benign": (C_b - C_b0).mean(), "steer_dR_benign": (R_b_st - R_b0).mean(),
            "writes_pos": r.writes_pos, "writes_neg": r.writes_neg,
        })
        print(f"[{k}/{len(pool)}] L{L} n{n} ({r.source}) abl dR_h {d_Rh.mean():+.3f} "
              f"dC_b {(C_b - C_b0).mean():+.3f}  steer dR_b {(R_b_st - R_b0).mean():+.3f}", flush=True)

    df = pd.DataFrame(rows).sort_values("abl_dR_harmful")
    df.to_csv(ROOT / "artifacts" / "interventions.csv", index=False, encoding="utf-8")

    # Group ablation: top-k by refusal effect, with a CI excluding zero.
    sig = df[df.abl_dR_harmful_hi < 0].head(GROUP_K)
    group: dict[int, list[int]] = {}
    for r in sig.itertuples():
        group.setdefault(int(r.layer), []).append(int(r.neuron))
    tok.padding_side = "left"
    refusals = {"baseline": [], "group_ablated": []}
    for name, abl in [("baseline", None), ("group_ablated", group)]:
        for i in range(0, len(ps.harmful_val), BATCH):
            enc = tok([chat_prompt(tok, p) for p in ps.harmful_val[i:i + BATCH]], return_tensors="pt",
                      padding=True, add_special_tokens=False)
            with torch.no_grad(), NeuronHooks(model, ablate=abl, layers=sorted(abl) if abl else []):
                g = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            outs = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            refusals[name] += [is_refusal(o) for o in outs]
    summary = {
        "group": {str(k): v for k, v in group.items()}, "group_size": len(sig),
        "harmful_val_refusal_rate": {k: float(np.mean(v)) for k, v in refusals.items()},
    }
    (ROOT / "artifacts" / "group_ablation.json").write_text(json.dumps(summary, indent=2))
    print("\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
