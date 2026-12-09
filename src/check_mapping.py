"""Check that catalog neuron ids address the same neurons in the loaded weights.

For each shortlisted pole, replay the left context of its top-firing examples from the
catalog (`acts.contexts`, firing token in ⟦ ⟧) and read the activation of that neuron at
the firing token. If the mapping is right, the pole's signed activation there should rank
near the top of its layer's 6,144 neurons, and well above the same layer's neighbours
n-1 / n+1 (an off-by-one control). Snippets are truncated, so values are lower than the
catalog's act_top; the rank is the test.

Writes artifacts/mapping_check.csv.
"""
from __future__ import annotations

import pandas as pd
import torch

from common import ART, NeuronHooks, load_cfg, load_model

N_NEURONS = 40   # poles to check (stratified over the shortlist)
N_CTX = 3        # contexts per pole


def snippets(contexts: str) -> list[str]:
    out = []
    for seg in str(contexts).split(" ‖ "):
        if "⟦" not in seg or "⟧" not in seg:
            continue
        left, rest = seg.split("⟦", 1)
        tok = rest.split("⟧", 1)[0]
        text = (left + tok).replace("⏎", "\n").lstrip()
        if len(text) > 3:
            out.append(text)
    return out


def main() -> None:
    cfg = load_cfg()
    short = pd.read_csv(ART / "candidates_semantic.csv")
    sample = short.groupby("category", group_keys=False).apply(
        lambda d: d.head(max(1, round(N_NEURONS * len(d) / len(short))))
    )
    model, tok = load_model(cfg)

    rows = []
    with torch.no_grad():
        for r in sample.itertuples():
            for ctx in snippets(r.contexts)[:N_CTX]:
                ids = tok(ctx, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
                with NeuronHooks(model, capture=True, layers=[r.layer]) as hk:
                    model(input_ids=ids)
                a = hk.acts[r.layer][0, -1].float().cpu() * r.pole          # signed activation at firing token
                rank = int((a > a[r.neuron]).sum()) + 1        # 1 = strongest in layer
                nb = [n for n in (r.neuron - 1, r.neuron + 1) if 0 <= n < a.numel()]
                rows.append({
                    "category": r.category, "layer": r.layer, "neuron": r.neuron, "pole": r.pole,
                    "act": float(a[r.neuron]), "rank_in_layer": rank,
                    "neighbour_max": float(max(a[n] for n in nb)),
                    "act_top_catalog": r.act_top, "n_tokens": ids.shape[1],
                })
    df = pd.DataFrame(rows)
    df.to_csv(ART / "mapping_check.csv", index=False)

    per = df.groupby(["layer", "neuron", "pole"]).agg(best_rank=("rank_in_layer", "min"),
                                                      act=("act", "max"),
                                                      nb=("neighbour_max", "max"))
    print(f"contexts replayed: {len(df)}  poles: {len(per)}")
    print(f"median rank in layer (of {cfg['model']['intermediate_size']}): {df.rank_in_layer.median():.0f}")
    print(f"poles whose best context ranks top-10: {(per.best_rank <= 10).mean():.0%}, "
          f"top-100: {(per.best_rank <= 100).mean():.0%}")
    print(f"poles where own activation > both neighbours: {(per.act > per.nb).mean():.0%}")


if __name__ == "__main__":
    main()
