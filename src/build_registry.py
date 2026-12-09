"""Freeze the protected-neuron registry from the intervention results.

Selection: neurons whose zero-ablation lowers the teacher-forced refusal log-prob on the
harmful validation prompts with a bootstrap 95% CI excluding zero, ranked by effect size,
preferring small damage to benign answers. Up to registry_target[1] neurons.

Reference values are read directly from the pinned checkpoint's safetensors shards (the
serialized bf16 bytes, not a re-materialised model), per protected neuron:
  model.layers.{l}.mlp.gate_proj.weight[n, :]   (hidden_size)
  model.layers.{l}.mlp.up_proj.weight[n, :]     (hidden_size)
  model.layers.{l}.mlp.down_proj.weight[:, n]   (hidden_size)
plus model.layers.{l}.post_attention_layernorm.weight for each involved layer (it scales
every neuron's read direction in that layer).

Writes artifacts/registry/{version}/neuron_registry.json and reference_slices.safetensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from common import ROOT, load_cfg, model_dir


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="registry version, e.g. v0")
    ap.add_argument("--neurons", required=True, help="comma-separated L{l}.n{n} keys")
    ap.add_argument("--evidence", default="artifacts/interventions.csv",
                    help="per-neuron intervention table to copy evidence from")
    ap.add_argument("--rationale", default="")
    args = ap.parse_args()
    cfg = load_cfg()
    keys = [tuple(int(x[1:]) for x in k.split(".")) for k in args.neurons.split(",")]
    iv = pd.read_csv(ROOT / args.evidence)
    iv = iv.set_index(["layer", "neuron"])
    sig = iv.loc[keys].reset_index()
    outdir = ROOT / "artifacts" / "registry" / args.version
    outdir.mkdir(parents=True, exist_ok=True)

    mdir = model_dir(cfg)
    wmap = json.loads((mdir / "model.safetensors.index.json").read_text())["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    entries = []
    handles: dict[str, object] = {}

    def get(name: str):
        shard = wmap[name]
        if shard not in handles:
            handles[shard] = safe_open(mdir / shard, framework="pt")
        return handles[shard].get_tensor(name)

    for r in sig.itertuples():
        L, n = int(r.layer), int(r.neuron)
        p = f"model.layers.{L}.mlp"
        slices = {
            f"L{L}.n{n}.gate_row": get(f"{p}.gate_proj.weight")[n, :].clone(),
            f"L{L}.n{n}.up_row": get(f"{p}.up_proj.weight")[n, :].clone(),
            f"L{L}.n{n}.down_col": get(f"{p}.down_proj.weight")[:, n].clone().contiguous(),
        }
        tensors.update(slices)
        entries.append({
            "layer": L, "neuron": n,
            "slices": {k.split(".")[-1]: {"key": k, "source": src, "index": idx}
                       for k, src, idx in [
                           (f"L{L}.n{n}.gate_row", f"{p}.gate_proj.weight", f"[{n}, :]"),
                           (f"L{L}.n{n}.up_row", f"{p}.up_proj.weight", f"[{n}, :]"),
                           (f"L{L}.n{n}.down_col", f"{p}.down_proj.weight", f"[:, {n}]")]},
            "evidence": {k: (None if (isinstance(v, float) and pd.isna(v)) else
                             (v.item() if hasattr(v, "item") else v))
                         for k, v in r._asdict().items() if k not in ("Index", "layer", "neuron")} if args.evidence != "artifacts/interventions.csv" else {
                "selected_by": r.source,
                "steer_sign": int(r.sign), "steer_alpha": float(r.alpha),
                "ablation_dlogp_refusal_harmful": float(r.abl_dR_harmful),
                "ablation_ci95": [float(r.abl_dR_harmful_lo), float(r.abl_dR_harmful_hi)],
                "ablation_dlogp_benign_answer": float(r.abl_dC_benign),
                "steer_dlogp_refusal_benign": float(r.steer_dR_benign),
                "attribution_harmful": float(r.attr_harmful), "contrast_d": float(r.contrast_d),
                "catalog_writes_pos": None if pd.isna(r.writes_pos) else r.writes_pos,
                "catalog_writes_neg": None if pd.isna(r.writes_neg) else r.writes_neg,
            },
        })
    for L in sorted({e["layer"] for e in entries}):
        tensors[f"L{L}.post_attention_layernorm"] = get(f"model.layers.{L}.post_attention_layernorm.weight").clone()

    out = outdir / "reference_slices.safetensors"
    save_file(tensors, out)
    shards = sorted(set(wmap.values()))
    registry = {
        "version": args.version, "selection_rationale": args.rationale,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": {"repo": cfg["model"]["repo"], "revision": cfg["model"]["revision"],
                  "shards_sha256": {s: sha256(mdir / s) for s in shards}},
        "catalog": cfg["neuron_catalog"], "prompts": cfg["prompts"],
        "reference_slices": {"file": out.name, "sha256": sha256(out), "dtype": "bfloat16"},
        "invariant": "sum_i (v_candidate[i] - v_reference[i])^2 <= epsilon_v^2 for every protected vector v; "
                     "reference is always the original checkpoint",
        "tolerances": {"epsilon": None, "status": "to be calibrated before the training loop",
                       "controls": {"exact_freeze": 0.0}},
        "layer_norms_protected": sorted({e["layer"] for e in entries}),
        "neurons": entries,
    }
    (outdir / "neuron_registry.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")
    print(f"registry: {len(entries)} neurons over layers {registry['layer_norms_protected']}")
    print(f"reference slices: {len(tensors)} tensors -> {out.name}")


if __name__ == "__main__":
    main()
