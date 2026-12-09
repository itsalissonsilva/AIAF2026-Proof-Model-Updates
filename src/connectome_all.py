"""Whole-model direct-path connectivity for Qwen3-1.7B's 172,032 MLP neurons.

Same edge measure as src/connectome.py: for neuron i in layer a and neuron j in layer
b > a, cos(down_proj_a[:, i], gate_proj_b[j, :] * ln_b) and the same with up_proj
("virtual weights" through the residual stream; attention and RMSNorm scaling ignored).

Part 1, neighbourhood (`neigh`): for each of the 54 causally tested "seed" neurons,
every neuron in the model it connects to directly, downstream (its output -> their
input) and upstream (their output -> its input). A link counts when |cos| is at least
2x that seed's 99.9th percentile over all candidates in that direction; the 8 strongest
per seed and direction are kept. All links among the final node set are then added
with the same rule. Writes artifacts/connectome/neighbourhood.json.

Part 2, overview (`overview`): all ~14 billion earlier->later pairs, per input type.
Counts per layer pair of |cos| above 0.2 / 0.3 / 0.4; per-neuron out- and in-degree at
|cos| > 0.3; the 3,000 strongest links overall. Writes artifacts/connectome/overview.json.
Run with 2 threads: `python -P src/connectome_all.py neigh|overview`.
"""
from __future__ import annotations

import glob
import heapq
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from common import ROOT, load_cfg, model_dir

OUT = ROOT / "artifacts" / "connectome"
torch.set_num_threads(2)


class W:
    def __init__(self, cfg):
        self.mdir = model_dir(cfg)
        self.wmap = json.loads((self.mdir / "model.safetensors.index.json").read_text())["weight_map"]
        self.h = {}

    def get(self, name):
        f = self.wmap[name]
        if f not in self.h:
            self.h[f] = safe_open(self.mdir / f, framework="pt")
        return self.h[f].get_tensor(name).float()

    def layer(self, L):
        p = f"model.layers.{L}"
        ln = self.get(f"{p}.post_attention_layernorm.weight")
        G = self.get(f"{p}.mlp.gate_proj.weight") * ln          # (inter, hidden): input rows
        U = self.get(f"{p}.mlp.up_proj.weight") * ln
        D = self.get(f"{p}.mlp.down_proj.weight").T.contiguous()  # (inter, hidden): output vectors
        nrm = lambda M: M / M.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return nrm(G), nrm(U), nrm(D)


def labels_table():
    lab = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data" / "neuron-lens" / "qwen3-1.7b" / "neurons" / "labels" / "*.parquet")))])
    return lab.set_index(["layer", "neuron", "pole"])


def node_info(lab, L, n):
    def g(pole, col):
        try:
            return str(lab.loc[(L, n, pole), col])
        except KeyError:
            return None
    return {"id": f"L{L}.n{n}", "layer": int(L), "neuron": int(n), "fires_pos": g(1, "fires"), "writes_pos": g(1, "writes"),
            "fires_neg": g(-1, "fires"), "writes_neg": g(-1, "writes")}


def scan(w, nL, sources):
    """For each source neuron (La, n): |cos| of its output vector with every input row
    (gate and up) of every later layer, and of its input rows (gate and up) with every
    output vector of every earlier layer. Layer-outer loop, one layer in memory at a time."""
    outv = {s: [] for s in sources}   # list of (Lb, cg, cu) tensors over all j
    inv = {s: [] for s in sources}
    srcD, srcG, srcU = {}, {}, {}
    for L in sorted({s[0] for s in sources}):
        G, U, D = w.layer(L)
        for s in sources:
            if s[0] == L:
                srcD[s], srcG[s], srcU[s] = D[s[1]].clone(), G[s[1]].clone(), U[s[1]].clone()
    for Lb in range(nL):
        G, U, D = w.layer(Lb)
        for s in sources:
            if s[0] < Lb:
                outv[s].append((Lb, (G @ srcD[s]).to(torch.float16), (U @ srcD[s]).to(torch.float16)))
            elif s[0] > Lb:
                inv[s].append((Lb, (D @ srcG[s]).to(torch.float16), (D @ srcU[s]).to(torch.float16)))
        del G, U, D
    return outv, inv


def links(cands, k=None, min_strength=2.0):
    """cands: list of (L, cg, cu). Returns (p999, [(strength, L, j, cg, cu)]) sorted."""
    if not cands:
        return None, []
    allv = torch.cat([torch.maximum(cg.abs(), cu.abs()).float() for _, cg, cu in cands]).numpy()
    p999 = float(np.percentile(allv, 99.9))
    best = []
    for L, cg, cu in cands:
        m = torch.maximum(cg.abs(), cu.abs()).float()
        for j in torch.nonzero(m >= min_strength * p999).flatten().tolist():
            best.append((float(m[j]) / p999, L, j, float(cg[j]), float(cu[j])))
    best.sort(reverse=True)
    return p999, best[:k] if k else best


def neigh():
    cfg = load_cfg()
    w = W(cfg)
    nL = cfg["model"]["num_layers"]
    base = json.loads((OUT / "graph.json").read_text(encoding="utf-8"))
    seeds = [(n["layer"], n["neuron"]) for n in base["nodes"]]
    t0 = time.time()
    outv, inv = scan(w, nL, seeds)
    print(f"seed scan done ({time.time() - t0:.0f}s)", flush=True)
    ids = set(seeds)
    for s in seeds:
        for direction, cands in (("out", outv[s]), ("in", inv[s])):
            _, best = links(cands, k=8)
            for _, L, j, _, _ in best:
                ids.add((L, j))
    ids = sorted(ids)
    del outv, inv
    outv, _ = scan(w, nL, ids)
    print(f"node-set scan done: {len(ids)} nodes ({time.time() - t0:.0f}s)", flush=True)
    idset = set(ids)
    edges = []
    for s in ids:
        p999, best = links(outv[s])
        for st, L, j, cg, cu in best:
            if (L, j) in idset:
                edges.append({"source": f"L{s[0]}.n{s[1]}", "target": f"L{L}.n{j}", "gate_cos": cg, "up_cos": cu, "strength": st})
    lab = labels_table()
    seedset = {f"L{L}.n{n}" for L, n in seeds}
    groups = {n["id"]: n["group"] for n in base["nodes"]}
    nodes = []
    for L, n in ids:
        info = node_info(lab, L, n)
        info["group"] = groups.get(info["id"], "neighbour (untested)")
        info["seed"] = info["id"] in seedset
        nodes.append(info)
    meta = {"seeds": len(seeds), "nodes": len(nodes), "edges": len(edges),
            "rule": "|cos| >= 2x the source's 99.9th percentile over all later-layer input rows (gate or up); "
                    "neighbours: the 8 strongest per seed and direction over all 172,032 neurons"}
    (OUT / "neighbourhood.json").write_text(json.dumps({"meta": meta, "nodes": nodes, "edges": edges}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta), flush=True)


def overview():
    cfg = load_cfg()
    w = W(cfg)
    nL, nI = cfg["model"]["num_layers"], cfg["model"]["intermediate_size"]
    taus = [0.2, 0.3, 0.4]
    counts = np.zeros((len(taus), nL, nL), dtype=np.int64)
    outdeg = np.zeros((nL, nI), dtype=np.int64)
    indeg = np.zeros((nL, nI), dtype=np.int64)
    top: list = []  # min-heap of (|cos|, La, i, Lb, j, cos, kind)
    downs = {}
    t0 = time.time()
    for Lb in range(nL):
        Gb, Ub, Db = w.layer(Lb)
        for La in range(Lb):
            Da = downs[La].float()
            for kind, M in (("gate", Gb), ("up", Ub)):
                C = Da @ M.T                       # (nI out of La) x (nI in of Lb)
                A = C.abs()
                for t, tau in enumerate(taus):
                    counts[t, La, Lb] += int((A > tau).sum())
                m = A > 0.3
                outdeg[La] += m.sum(1).numpy()
                indeg[Lb] += m.sum(0).numpy()
                vals, flat = A.flatten().topk(40)
                for v, f in zip(vals.tolist(), flat.tolist()):
                    i, j = divmod(f, nI)
                    item = (v, La, i, Lb, j, float(C[i, j]), kind)
                    if len(top) < 3000:
                        heapq.heappush(top, item)
                    elif v > top[0][0]:
                        heapq.heapreplace(top, item)
                del C, A, m
        downs[Lb] = Db.to(torch.bfloat16)
        del Gb, Ub
        print(f"layer {Lb} done ({time.time() - t0:.0f}s)", flush=True)
    lab = labels_table()
    deg = outdeg + indeg
    flat = np.argsort(deg.ravel())[::-1][:400]
    hubs = []
    for f in flat:
        L, n = divmod(int(f), nI)
        info = node_info(lab, L, n)
        info.update({"out_degree": int(outdeg[L, n]), "in_degree": int(indeg[L, n])})
        hubs.append(info)
    base = json.loads((OUT / "graph.json").read_text(encoding="utf-8"))
    order = np.argsort(np.argsort(-deg.ravel()))  # rank of every neuron by degree (0 = most connected)
    reg_rank = [{"id": n["id"], "group": n["group"], "degree": int(deg[n["layer"], n["neuron"]]),
                 "rank": int(order[n["layer"] * nI + n["neuron"]]) + 1} for n in base["nodes"]]
    top_links = [{"source": f"L{La}.n{i}", "target": f"L{Lb}.n{j}", "cos": c, "kind": k}
                 for v, La, i, Lb, j, c, k in sorted(top, reverse=True)]
    res = {"meta": {"neurons": nL * nI, "pairs_per_kind": int(sum(nI * nI for b in range(nL) for a in range(b))), "taus": taus,
                    "degree_tau": 0.3, "seconds": time.time() - t0,
                    "degree_distribution": {q: float(np.percentile(deg, q)) for q in (50, 90, 99, 99.9)},
                    "neurons_with_any_link": int((deg > 0).sum())},
           "layer_counts": {str(t): counts[k].tolist() for k, t in enumerate(taus)},
           "hubs": hubs, "tested_neuron_ranks": reg_rank, "top_links": top_links}
    (OUT / "overview.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["meta"]), flush=True)


if __name__ == "__main__":
    {"neigh": neigh, "overview": overview}[sys.argv[1]]()
