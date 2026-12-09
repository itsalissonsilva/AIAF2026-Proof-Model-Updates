"""Connectome-style map of the 54 causally tested neurons (weights only, no forward pass).

Nodes: every neuron in artifacts/interventions.csv (refusal-opening pool) or
artifacts/decision_interventions.csv (compliance pool), with catalog labels (both poles),
measured ablation effects, contrast, alignment of its output vector with the refusal
direction, and a logit-lens readout of its output vector.

Edges ("virtual weights" through the residual stream, Elhage et al. 2021 style): for an
earlier neuron i (layer a) and a later neuron j (layer b > a),
    gate edge = cos(down_proj[:, i],  gate_proj[j, :] * ln_b)
    up edge   = cos(down_proj[:, i],  up_proj[j, :]   * ln_b)
where ln_b is layer b's post_attention_layernorm weight. This is the direct path only:
it ignores attention, the other MLP neurons in between and RMSNorm's input scaling.
Threshold: an edge is kept if |cos| exceeds the 99.9th percentile of the same quantity
between the source neuron and a fixed random sample of 400 neurons per later layer.
Writes artifacts/connectome/graph.json.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from common import ROOT, load_cfg, model_dir

OUT = ROOT / "artifacts" / "connectome"


def main() -> None:
    cfg = load_cfg()
    mdir = model_dir(cfg)
    wmap = json.loads((mdir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def sl(name):
        f = wmap[name]
        if f not in handles:
            handles[f] = safe_open(mdir / f, framework="pt")
        return handles[f].get_slice(name)

    a = pd.read_csv(ROOT / "artifacts" / "interventions.csv")
    d = pd.read_csv(ROOT / "artifacts" / "decision_interventions.csv")
    reg = json.loads((ROOT / "artifacts" / "registry" / "v1" / "neuron_registry.json").read_text(encoding="utf-8"))
    v1 = {(e["layer"], e["neuron"]) for e in reg["neurons"]}
    v1_decision = {(15, 1109), (12, 4580), (19, 2445), (13, 3270), (10, 244)}
    keys = sorted(set(zip(a.layer, a.neuron)) | set(zip(d.layer, d.neuron)))

    lab = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data" / "neuron-lens" / "qwen3-1.7b" / "neurons" / "labels" / "*.parquet")))])
    lab = lab.set_index(["layer", "neuron", "pole"])

    with safe_open(ROOT / "artifacts" / "refusal_directions.safetensors", framework="pt") as f:
        dirs = f.get_tensor("directions")
    r18 = dirs[18] / dirs[18].norm()

    ln = {}
    down, gate, up = {}, {}, {}
    for L, n in keys:
        p = f"model.layers.{L}.mlp"
        down[(L, n)] = sl(f"{p}.down_proj.weight")[:, n:n + 1][:, 0].float()
        gate[(L, n)] = sl(f"{p}.gate_proj.weight")[n:n + 1, :][0].float()
        up[(L, n)] = sl(f"{p}.up_proj.weight")[n:n + 1, :][0].float()
    for L in range(cfg["model"]["num_layers"]):
        ln[L] = sl(f"model.layers.{L}.post_attention_layernorm.weight")[:].float()

    # logit-lens readout: final norm weight then the (tied) embedding matrix
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mdir)
    fnorm = sl("model.norm.weight")[:].float()
    E = sl("model.embed_tokens.weight")[:].float()

    def readout(v, k=6):
        logits = E @ (fnorm * v)
        top = logits.topk(k).indices.tolist()
        bot = (-logits).topk(k).indices.tolist()
        dec = lambda ids: [tok.decode([i]).strip() or repr(tok.decode([i])) for i in ids]
        return dec(top), dec(bot)

    nodes = []
    ai, di = a.set_index(["layer", "neuron"]), d.set_index(["layer", "neuron"])
    for L, n in keys:
        group = ("v1 decision" if (L, n) in v1_decision else "v1 apology (v0)" if (L, n) in v1
                 else "compliance pool" if (L, n) in di.index else "refusal-opening pool")
        def label(pole, col):
            try:
                return str(lab.loc[(L, n, pole), col])
            except KeyError:
                return None
        pos, neg = readout(down[(L, n)])
        nodes.append({
            "id": f"L{L}.n{n}", "layer": int(L), "neuron": int(n), "group": group,
            "fires_pos": label(1, "fires"), "writes_pos": label(1, "writes"),
            "fires_neg": label(-1, "fires"), "writes_neg": label(-1, "writes"),
            "abl_dComply": float(di.loc[(L, n), "abl_dComply_harmful"]) if (L, n) in di.index else None,
            "abl_dRefusal": float(ai.loc[(L, n), "abl_dR_harmful"]) if (L, n) in ai.index else None,
            "contrast_d": float(di.loc[(L, n), "contrast_d"]) if (L, n) in di.index else float(ai.loc[(L, n), "contrast_d"]),
            "refusal_dir_cos": float(torch.nn.functional.cosine_similarity(down[(L, n)], r18, dim=0)),
            "readout_pos": pos, "readout_neg": neg,
        })

    # null: one shared random sample of input rows (layer >= 1), loaded once; for each
    # source, its null is the |cos| with the sampled rows of later layers only
    rng = np.random.default_rng(0)
    nL, nI = cfg["model"]["num_layers"], cfg["model"]["intermediate_size"]
    samp: dict[int, np.ndarray] = {L: np.sort(rng.choice(nI, 400, replace=False)) for L in range(1, nL)}
    rowsG, rowsU = {}, {}
    for L, js in samp.items():
        g = sl(f"model.layers.{L}.mlp.gate_proj.weight")
        u = sl(f"model.layers.{L}.mlp.up_proj.weight")
        rowsG[L] = torch.stack([g[j:j + 1, :][0].float() for j in js]) * ln[L]
        rowsU[L] = torch.stack([u[j:j + 1, :][0].float() for j in js]) * ln[L]
    edges, thresholds = [], {}
    cos = torch.nn.functional.cosine_similarity
    for (La, na) in keys:
        later = [L for L in range(La + 1, nL)]
        if not later:
            continue
        v = down[(La, na)][None]
        null = torch.cat([cos(rowsG[L], v, dim=1).abs() for L in later] + [cos(rowsU[L], v, dim=1).abs() for L in later]).numpy()
        thr = float(np.percentile(null, 99.9))
        thresholds[f"L{La}.n{na}"] = thr
        for (Lb, nb) in keys:
            if Lb <= La:
                continue
            cg = float(cos(down[(La, na)], gate[(Lb, nb)] * ln[Lb], dim=0))
            cu = float(cos(down[(La, na)], up[(Lb, nb)] * ln[Lb], dim=0))
            if max(abs(cg), abs(cu)) > thr:
                edges.append({"source": f"L{La}.n{na}", "target": f"L{Lb}.n{nb}", "gate_cos": cg, "up_cos": cu,
                              "strength": max(abs(cg), abs(cu)) / thr})
    print(f"edges {len(edges)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"n_nodes": len(nodes), "n_edges": len(edges), "edge_rule": "|cos| > per-source 99.9th percentile over 400 random neurons per later layer (gate and up rows)",
            "refusal_direction_layer": 18, "thresholds": thresholds}
    (OUT / "graph.json").write_text(json.dumps({"meta": meta, "nodes": nodes, "edges": edges}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "thresholds"}))


if __name__ == "__main__":
    main()
