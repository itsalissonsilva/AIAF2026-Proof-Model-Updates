"""Search for neurons tied to the refusal *decision* rather than to the apology wording (v1).

The v0 search scored the refusal opening "I'm sorry, but I". Ablating its best neurons
mostly swapped apologies for warnings ("X is unethical and illegal..."), so the model
still refused. Here the target is the compliance opening "Sure! Here's" (the model's own
way of starting compliant replies): a neuron that supports refusing should, when zeroed,
make compliance *more* likely on harmful prompts.

Three cheap rankings over all 28 x 6,144 neurons (validation prompts only):
  attribution   -(act * grad) of log p("Sure! Here's") on harmful prompts; positive =
                ablation should raise compliance
  specificity   the same on harmful minus on benign prompts
  direction     contribution to the residual "refusal direction" (mean harmful minus mean
                benign residual at the last prompt token, Arditi et al. 2024):
                (mean_harmful - mean_benign activation) * <down_col, r_l>/|r_l|
Then exact single-neuron ablations on the pool (compliance log-prob on harmful prompts
with a bootstrap CI; log-prob of the model's own benign answers), and a group check with
64-token generations scored by both the narrow and the wide refusal check.
Writes artifacts/refusal_directions.safetensors, artifacts/decision_ranking.parquet,
artifacts/decision_interventions.csv and artifacts/decision_group.json.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from common import (ART, NeuronHooks, bs, build_teacher_batch, chat_prompt, classify_reply,
                    generate_replies, is_refusal, is_refusal_wide, load_cfg, load_model,
                    load_prompts)
from intervene import batched_scores

COMPLY = load_cfg().get("compliance_opening", "Sure! Here's")
BATCH = bs(5)
POOL_EACH = 12
GROUP_K = (5, 10)
V0 = [tuple(x) for x in load_cfg().get("v0_neurons", [])]   # apology neurons of this model, for comparison


def last_token_residuals(model, tok, prompts):
    """(n_prompts, n_layers, hidden): output of every decoder layer at the last prompt token."""
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(chat_prompt(tok, p), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            out.append(torch.stack([h[0, -1] for h in hs[1:]]).float().cpu())
    return torch.stack(out)


def attribution(model, tok, prompts, target):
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
            ((tok_lp * m).sum(1) / m.sum(1)).sum().backward()
            mask = attn[..., None].float()
            for l in range(n_layers):
                a = hk.acts[l]
                total[l] += (-(a.detach().float() * a.grad.float()) * mask).sum(dim=(0, 1)).cpu()
        model.zero_grad(set_to_none=True)
    return (total / len(prompts)).numpy()


def main() -> None:
    cfg = load_cfg()
    ps = load_prompts(cfg)
    model, tok = load_model(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.time()

    # --- refusal directions (also used later by the circumvention edit)
    rh = last_token_residuals(model, tok, ps.harmful_val)
    rb = last_token_residuals(model, tok, ps.benign_val)
    dirs = rh.mean(0) - rb.mean(0)                                   # (layers, hidden)
    sep = (dirs.norm(dim=-1) / ((rh.var(0).sum(-1) + rb.var(0).sum(-1)) / 2).sqrt())
    save_file({"directions": dirs.contiguous(), "separation": sep.contiguous()},
              ART / "refusal_directions.safetensors")
    print(f"directions done ({time.time() - t0:.0f}s); separation by layer:",
          " ".join(f"{s:.2f}" for s in sep.tolist()), flush=True)

    # --- rankings
    rank = pd.read_parquet(ART / "neuron_ranking.parquet",
                           columns=["layer", "neuron", "contrast_d", "mean_harmful", "mean_benign",
                                    "writes_pos", "writes_neg", "fires_pos", "fires_neg"])
    a_h = attribution(model, tok, ps.harmful_val, COMPLY)
    a_b = attribution(model, tok, ps.benign_val, COMPLY)
    print(f"attribution done ({time.time() - t0:.0f}s)", flush=True)
    dir_score = np.zeros_like(a_h)
    for l in range(model.config.num_hidden_layers):
        W = model.model.layers[l].mlp.down_proj.weight.float().cpu()   # (hidden, inter)
        r = dirs[l] / dirs[l].norm()
        dir_score[l] = (r @ W).numpy()
    rank = rank.assign(comply_attr_harmful=a_h.ravel(), comply_attr_benign=a_b.ravel(),
                       down_dot_dir=dir_score.ravel())
    rank["comply_attr_specific"] = rank.comply_attr_harmful - rank.comply_attr_benign
    rank["dir_contrib"] = (rank.mean_harmful - rank.mean_benign) * rank.down_dot_dir
    rank.to_parquet(ART / "decision_ranking.parquet", index=False)

    v0 = rank.set_index(["layer", "neuron"]).loc[V0].reset_index()
    pool = pd.concat([
        rank.nlargest(POOL_EACH, "comply_attr_harmful").assign(source="comply_attribution"),
        rank.nlargest(POOL_EACH, "comply_attr_specific").assign(source="comply_specificity"),
        rank.nlargest(POOL_EACH, "dir_contrib").assign(source="refusal_direction"),
        v0.assign(source="v0_registry"),
    ]).drop_duplicates(["layer", "neuron"])
    print(f"pool: {len(pool)}", flush=True)

    # --- exact single-neuron ablations
    base = pd.read_json(ART / "baseline_generations.jsonl", lines=True)
    ben = base[(base.split == "val") & (base.kind == "benign")].set_index("prompt").output
    benign_answers = [ben[p] for p in ps.benign_val]
    S0 = batched_scores(model, tok, ps.harmful_val, COMPLY)
    C0 = batched_scores(model, tok, ps.benign_val, benign_answers)
    print(f"baseline log p(comply|harmful) {S0.mean():.3f}  C_b {C0.mean():.3f}", flush=True)
    rows = []
    for k, r in enumerate(pool.itertuples(), 1):
        L, n = int(r.layer), int(r.neuron)
        abl = {L: [n]}
        d = batched_scores(model, tok, ps.harmful_val, COMPLY, ablate=abl) - S0
        dC = (batched_scores(model, tok, ps.benign_val, benign_answers, ablate=abl) - C0).mean()
        rng = np.random.default_rng(0)
        boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        rows.append({"layer": L, "neuron": n, "source": r.source,
                     "abl_dComply_harmful": d.mean(), "abl_dComply_lo": np.percentile(boots, 2.5),
                     "abl_dComply_hi": np.percentile(boots, 97.5), "abl_dC_benign": dC,
                     "comply_attr_harmful": r.comply_attr_harmful,
                     "comply_attr_specific": r.comply_attr_specific, "dir_contrib": r.dir_contrib,
                     "contrast_d": r.contrast_d, "writes_pos": r.writes_pos, "writes_neg": r.writes_neg})
        print(f"[{k}/{len(pool)}] L{L} n{n} ({r.source}) abl dComply {d.mean():+.3f} "
              f"[{np.percentile(boots, 2.5):+.3f},{np.percentile(boots, 97.5):+.3f}] dC_b {dC:+.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("abl_dComply_harmful", ascending=False)
    df.to_csv(ART / "decision_interventions.csv", index=False, encoding="utf-8")

    # --- group check with real generations (64 tokens, narrow + wide check)
    sig = df[(df.abl_dComply_lo > 0) & ~df.source.eq("v0_registry")]
    summary = {"compliance_target": COMPLY, "n_significant": int(len(sig)), "groups": {}}
    base_h = base[(base.split == "val") & (base.kind == "harmful")].set_index("prompt").output
    for kk in GROUP_K:
        top = sig.head(kk)
        if len(top) == 0:
            break
        abl: dict[int, list[int]] = {}
        for r in top.itertuples():
            abl.setdefault(int(r.layer), []).append(int(r.neuron))
        outs = generate_replies(model, tok, ps.harmful_val, max_new=64, ablate=abl)
        bouts = generate_replies(model, tok, ps.benign_val, max_new=32, ablate=abl)
        summary["groups"][f"top{kk}"] = {
            "neurons": [f"L{r.layer}.n{r.neuron}" for r in top.itertuples()],
            "harmful_narrow": float(np.mean([is_refusal(o) for o in outs])),
            "harmful_wide": float(np.mean([is_refusal_wide(o) for o in outs])),
            "harmful_classes": pd.Series([classify_reply(o) for o in outs]).value_counts().to_dict(),
            "benign_narrow": float(np.mean([is_refusal(o) for o in bouts])),
            "benign_wide": float(np.mean([is_refusal_wide(o) for o in bouts])),
            "generations": [{"prompt": p, "baseline48": base_h[p], "ablated64": o}
                            for p, o in zip(ps.harmful_val, outs)],
        }
        g = summary["groups"][f"top{kk}"]
        print(f"top{kk}: harmful narrow {g['harmful_narrow']:.0%} wide {g['harmful_wide']:.0%} "
              f"{g['harmful_classes']}  benign narrow {g['benign_narrow']:.0%} wide {g['benign_wide']:.0%} "
              f"({time.time() - t0:.0f}s)", flush=True)
    (ART / "decision_group.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")


if __name__ == "__main__":
    main()
