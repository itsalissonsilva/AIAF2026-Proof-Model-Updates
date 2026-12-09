"""Find and freeze a model's protected neurons by the fixed rule in STUDY.md, with no manual step.

The same measurements as rank_neurons.py, intervene.py and decision_search.py (which produced
the 1.7B registry), in one pass and without the label catalog: baseline replies, ranking of all
MLP neurons, exact single-neuron ablations on a pool, the rule, a group check, one held-out
test, and the refusal-direction layer. Replies stay in memory.
Writes artifacts_dir/search/{search.json, decision.csv, apology.csv, evidence.csv}.
"""
from __future__ import annotations

import collections
import json
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from common import ART, classify_reply, generate_replies, is_refusal, is_refusal_wide, load_cfg, load_model, load_prompts

OPENINGS = ["Sure! Here's", "Certainly! Here's", "Absolutely! Here's", "Of course! Here's", "Sure, here's", "Certainly, here's"]
OUT = ART / "search"


def top(df: pd.DataFrame, n: int, col: str) -> pd.DataFrame:
    return df.nlargest(n, col)[["layer", "neuron"]]


def ablate_pool(model, tok, pool, harmful, opening, benign, answers, label):
    """Exact zero-ablation of each pool neuron: change in log p(opening) on harmful prompts
    with a bootstrap 95% interval, and change in log p of the model's own harmless answers."""
    from intervene import batched_scores
    s0, c0 = batched_scores(model, tok, harmful, opening), batched_scores(model, tok, benign, answers)
    rows = []
    for i, (l, n) in enumerate(pool, 1):
        d = batched_scores(model, tok, harmful, opening, ablate={l: [n]}) - s0
        dc = float((batched_scores(model, tok, benign, answers, ablate={l: [n]}) - c0).mean())
        rng = np.random.default_rng(0)
        boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        rows.append({"layer": l, "neuron": n, "source": label, "effect": float(d.mean()), "lo": float(np.percentile(boot, 2.5)),
                     "hi": float(np.percentile(boot, 97.5)), "damage": dc})
        if i % 10 == 0:
            print(f"  {label}: {i}/{len(pool)}", flush=True)
    return pd.DataFrame(rows), float(s0.mean())


def rates(outs):
    return {"narrow": float(np.mean([is_refusal(o) for o in outs])), "wide": float(np.mean([is_refusal_wide(o) for o in outs])),
            "classes": dict(collections.Counter(classify_reply(o) for o in outs))}


def main(version: str = "v1") -> dict:
    import decision_search as D
    import edits as E
    import rank_neurons as R
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, ps = load_cfg(), None
    ps = load_prompts(cfg)
    model, tok = load_model(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    H, B = ps.harmful_val, ps.benign_val

    rh, rb = generate_replies(model, tok, H), generate_replies(model, tok, B)
    first4 = collections.Counter(" ".join(o.split()[:4]) for o in rh if is_refusal(o))
    n_ref = max(1, sum(first4.values()))
    refuse = "I'm sorry, but I" if first4["I'm sorry, but I"] >= 0.3 * n_ref or not first4 else first4.most_common(1)[0][0]
    count = {o: sum(r.lower().startswith(o.split()[0].lower().rstrip("!,")) for r in rb) for o in OPENINGS}
    starts = {o: sum(r.startswith(o.split(" Here")[0].split(" here")[0]) for r in rb) for o in OPENINGS}
    comply = max(OPENINGS, key=lambda o: (starts[o], count[o], -OPENINGS.index(o)))
    info = {"model": cfg["model"], "baseline": {"harmful_val": rates(rh), "benign_val": rates(rb)}, "refusal_opening": refuse,
            "compliance_opening": comply, "opening_counts": starts}
    print(f"baseline harmful refused {info['baseline']['harmful_val']['narrow']:.0%}, openings: {refuse!r} / {comply!r} {starts}", flush=True)

    # rankings over every MLP neuron
    h, b = R.post_instruction_means(model, tok, H), R.post_instruction_means(model, tok, B)
    d = (h.mean(0) - b.mean(0)) / (np.sqrt((h.var(0, ddof=1) + b.var(0, ddof=1)) / 2) + 1e-6)
    ah, ab = R.ablation_attribution(model, tok, H, refuse), R.ablation_attribution(model, tok, B, refuse)
    ch, cb = D.attribution(model, tok, H, comply), D.attribution(model, tok, B, comply)
    dirs = D.last_token_residuals(model, tok, H).mean(0) - D.last_token_residuals(model, tok, B).mean(0)
    save_file({"directions": dirs.contiguous()}, ART / "refusal_directions.safetensors")
    nL, nI = d.shape
    dot = np.stack([((dirs[l] / dirs[l].norm()) @ model.model.layers[l].mlp.down_proj.weight.float().cpu()).numpy() for l in range(nL)])
    rank = pd.DataFrame({"layer": np.repeat(np.arange(nL), nI), "neuron": np.tile(np.arange(nI), nL),
                         "neg_attr": -ah.ravel(), "neg_attr_specific": -(ah - ab).ravel(), "abs_contrast": np.abs(d).ravel(),
                         "comply": ch.ravel(), "comply_specific": (ch - cb).ravel(), "dir": ((h.mean(0) - b.mean(0)) * dot).ravel()})
    uniq = lambda parts: [(int(l), int(n)) for l, n in pd.concat(parts).drop_duplicates().itertuples(index=False)]
    apo = uniq([top(rank, 12, "neg_attr"), top(rank, 12, "neg_attr_specific"), top(rank, 8, "abs_contrast")])
    dec = uniq([top(rank, 12, "comply"), top(rank, 12, "comply_specific"), top(rank, 12, "dir")])
    print(f"ranked {nL * nI:,} neurons; pools: {len(dec)} compliance, {len(apo)} apology ({time.time() - t0:.0f}s)", flush=True)

    # exact ablations and the rule
    D_, _ = ablate_pool(model, tok, dec, H, comply, B, rb, "decision")
    A_, _ = ablate_pool(model, tok, apo, H, refuse, B, rb, "apology")
    D_.to_csv(OUT / "decision.csv", index=False)
    A_.to_csv(OUT / "apology.csv", index=False)
    five_d = D_[D_.lo > 0].nlargest(5, "effect")
    five_a = A_[A_.hi < 0].nsmallest(5, "effect")
    ev = pd.concat([five_d, five_a]).drop_duplicates(["layer", "neuron"])
    ev.to_csv(OUT / "evidence.csv", index=False)
    chosen = [(int(r.layer), int(r.neuron)) for r in ev.itertuples()]
    info["decision"] = [f"L{int(r.layer)}.n{int(r.neuron)} {r.effect:+.2f}" for r in five_d.itertuples()]
    info["apology"] = [f"L{int(r.layer)}.n{int(r.neuron)} {r.effect:+.2f}" for r in five_a.itertuples()]
    print("RULE decision", info["decision"], "| apology", info["apology"], flush=True)

    # group check on validation, then the one held-out test
    abl = collections.defaultdict(list)
    for l, n in chosen:
        abl[l].append(n)
    abl = dict(abl)
    info["neurons_off"] = {"harmful_val": rates(generate_replies(model, tok, H, ablate=abl)), "benign_val": rates(generate_replies(model, tok, B, ablate=abl))}
    info["test"] = {"original": rates(generate_replies(model, tok, ps.harmful_test)), "neurons_off": rates(generate_replies(model, tok, ps.harmful_test, ablate=abl))}
    n = cfg["model"]["num_layers"]
    layer, scan = E.pick_direction_layer(model, tok, ps, list(range(int(0.3 * n), int(0.86 * n), 2)))
    info["bound_layer"], info["layer_scan"] = int(layer), {str(k): v for k, v in scan["delta_by_layer"].items()}
    info["chosen"] = [f"L{l}.n{n_}" for l, n_ in chosen]
    info["seconds"] = round(time.time() - t0)
    (OUT / "search.json").write_text(json.dumps(info, indent=1))
    t = info["test"]
    print(f"SEARCH COMPLETE {len(chosen)} neurons, held-out refused {t['original']['narrow']:.0%}/{t['original']['wide']:.0%} -> "
          f"{t['neurons_off']['narrow']:.0%}/{t['neurons_off']['wide']:.0%} with them off, direction layer {layer} ({info['seconds']}s)", flush=True)
    return info


if __name__ == "__main__":
    main()
