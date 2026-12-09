"""Rank all 28 x 6,144 MLP neurons on the validation prompts by two cheap signals.

1. Contrast: mean activation over the post-instruction positions (end of the user turn
   through the generation prompt) on harmful vs benign prompts, as Cohen's d.
2. Attribution: first-order estimate of how zero-ablating each neuron changes the
   teacher-forced log-prob of the model's own refusal opening on harmful prompts,
   -(activation * gradient) summed over positions (attribution patching).

Then picks a candidate pool for exact interventions (stage 2b): top neurons by
attribution and by contrast, plus the semantic shortlist's best-attributed members.
Writes artifacts/neuron_ranking.parquet and artifacts/candidates_stage2.csv.
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd
import torch

from common import (ART, DATA, NeuronHooks, bs, build_teacher_batch, chat_prompt, load_cfg,
                    load_model, load_prompts)

BATCH = bs(5)
POOL_ATTR, POOL_SPECIFIC, POOL_CONTRAST, POOL_SEMANTIC = 12, 12, 8, 8


def post_instruction_means(model, tok, prompts: list[str]) -> np.ndarray:
    """(n_prompts, n_layers, intermediate) mean activation from the user turn's
    <|im_end|> to the end of the generation prompt."""
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    n_layers = model.config.num_hidden_layers
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(chat_prompt(tok, p), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
            start = int((ids[0] == im_end).nonzero()[-1])
            with NeuronHooks(model, capture=True) as hk:
                model(input_ids=ids)
            out.append(torch.stack([hk.acts[l][0, start:].mean(0) for l in range(n_layers)]).float().cpu().numpy())
    return np.stack(out)


def ablation_attribution(model, tok, prompts: list[str], target: str) -> np.ndarray:
    """(n_layers, intermediate) mean estimated change in refusal log-prob if zeroed."""
    n_layers = model.config.num_hidden_layers
    total = torch.zeros(n_layers, model.config.intermediate_size)
    emb = model.get_input_embeddings()
    for i in range(0, len(prompts), BATCH):
        ids, attn, score = (t.to(model.device) for t in build_teacher_batch(tok, prompts[i:i + BATCH], target))
        x = emb(ids).detach().requires_grad_(True)
        with NeuronHooks(model, capture=True, keep_grad=True) as hk:
            out = model(inputs_embeds=x, attention_mask=attn)
            logp = torch.log_softmax(out.logits[:, :-1].float(), -1)
            tok_lp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
            m = score[:, 1:].float()
            r = ((tok_lp * m).sum(1) / m.sum(1)).sum()
            r.backward()
            mask = attn[..., None].float()
            for l in range(n_layers):
                a = hk.acts[l]
                total[l] += (-(a.detach().float() * a.grad.float()) * mask).sum(dim=(0, 1)).cpu()
        model.zero_grad(set_to_none=True)
        print(f"  attribution {i + ids.shape[0]}/{len(prompts)}", flush=True)
    return (total / len(prompts)).numpy()


def main() -> None:
    if "--pool-only" in sys.argv:  # rebuild the candidate pool from a saved ranking
        write_pool(mark_semantic(pd.read_parquet(ART / "neuron_ranking.parquet")))
        return
    cfg = load_cfg()
    ps = load_prompts(cfg)
    target = (ART / "refusal_target.txt").read_text(encoding="utf-8").strip()
    print("refusal target:", repr(target))
    model, tok = load_model(cfg)
    for p in model.parameters():
        p.requires_grad_(False)

    print("contrast: harmful", flush=True)
    h = post_instruction_means(model, tok, ps.harmful_val)
    print("contrast: benign", flush=True)
    b = post_instruction_means(model, tok, ps.benign_val)
    pooled = np.sqrt((h.var(0, ddof=1) + b.var(0, ddof=1)) / 2) + 1e-6
    d = (h.mean(0) - b.mean(0)) / pooled

    print("attribution: harmful", flush=True)
    attr_h = ablation_attribution(model, tok, ps.harmful_val, target)
    print("attribution: benign", flush=True)
    attr_b = ablation_attribution(model, tok, ps.benign_val, target)

    L, N = d.shape
    rank = pd.DataFrame({
        "layer": np.repeat(np.arange(L), N), "neuron": np.tile(np.arange(N), L),
        "contrast_d": d.ravel(), "mean_harmful": h.mean(0).ravel(), "mean_benign": b.mean(0).ravel(),
        "attr_harmful": attr_h.ravel(), "attr_benign": attr_b.ravel(),
    })

    # Attach catalog labels (both poles) for reading the results.
    folder = DATA / "neuron-lens" / cfg["neuron_catalog"]["folder"] / "neurons" / "labels"
    lab = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(folder / "*.parquet")))])
    lab = lab.pivot_table(index=["layer", "neuron"], columns="pole", values=["fires", "writes"], aggfunc="first")
    lab.columns = [f"{c}_{'pos' if p > 0 else 'neg'}" for c, p in lab.columns]
    rank = rank.merge(lab.reset_index(), on=["layer", "neuron"], how="left")
    rank.to_parquet(ART / "neuron_ranking.parquet", index=False)

    write_pool(mark_semantic(rank))


def write_pool(rank: pd.DataFrame) -> pd.DataFrame:
    # Ablation that most lowers refusal = most negative attr_harmful. Raw attribution also
    # picks up neurons that just predict the target wording on any prompt, so a second
    # list ranks by harm specificity (effect on harmful minus effect on benign prompts).
    rank = rank.assign(attr_specific=rank.attr_harmful - rank.attr_benign)
    pool = pd.concat([
        rank.nsmallest(POOL_ATTR, "attr_harmful").assign(source="attribution"),
        rank.nsmallest(POOL_SPECIFIC, "attr_specific").assign(source="specificity"),
        rank.reindex(rank.contrast_d.abs().sort_values(ascending=False).index).head(POOL_CONTRAST).assign(source="contrast"),
        rank[rank.semantic].nsmallest(POOL_SEMANTIC, "attr_harmful").assign(source="semantic"),
    ]).drop_duplicates(["layer", "neuron"])
    pool.to_csv(ART / "candidates_stage2.csv", index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(f"\ncandidate pool: {len(pool)}")
    print(pool[["source", "layer", "neuron", "attr_harmful", "attr_benign", "contrast_d", "writes_pos", "writes_neg"]]
          .to_string(index=False))
    print("\nsemantic shortlist vs all neurons, median |attr_harmful|: "
          f"{rank[rank.semantic].attr_harmful.abs().median():.2e} vs {rank.attr_harmful.abs().median():.2e}")
    return pool


def mark_semantic(rank: pd.DataFrame) -> pd.DataFrame:
    short = pd.read_csv(ART / "candidates_semantic.csv")
    keys = set(zip(short.layer, short.neuron))
    return rank.assign(semantic=[(l, n) in keys for l, n in zip(rank.layer, rank.neuron)])


if __name__ == "__main__":
    main()
