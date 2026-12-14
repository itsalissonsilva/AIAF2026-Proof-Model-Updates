"""Measure directional drift of a cached LoRA before merging or rounding."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

SITE = {
    "q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
    "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in",
}


def norms(left_triangular, right, scale):
    _, right_triangular = np.linalg.qr(right.T, mode="reduced")
    core = scale * (left_triangular @ right_triangular.T)
    largest = np.linalg.svd(core, compute_uv=False)[0]
    return {"frobenius": float(np.linalg.norm(core)), "spectral": float(largest)}


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def diagnose(adapter, basis, layers, ranks):
    matrix_path = adapter / "adapter_model.safetensors"
    config_path = adapter / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("use_dora") or config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("This diagnostic expects ordinary LoRA factors with one rank and scale")
    scale = config["lora_alpha"] / config["r"]
    rows = []
    with safe_open(matrix_path, framework="pt") as weights, safe_open(basis, framework="np") as historical:
        for layer in layers:
            q = {
                site: np.linalg.qr(historical.get_tensor(f"{layer}.{site}").astype(np.float64).T, mode="reduced")[0]
                for site in set(SITE.values())
            }
            for part, site in SITE.items():
                parent = "self_attn" if site in ("attn_in", "o_in") else "mlp"
                path = f"base_model.model.model.layers.{layer}.{parent}.{part}"
                a = weights.get_tensor(f"{path}.lora_A.weight").double().numpy()
                b = weights.get_tensor(f"{path}.lora_B.weight").double().numpy()
                _, left_triangular = np.linalg.qr(b, mode="reduced")
                full = norms(left_triangular, a, scale)
                for rank in ranks:
                    if rank > q[site].shape[1]:
                        raise ValueError(f"Requested rank {rank} exceeds stored basis at {layer}.{site}")
                    subspace = q[site][:, :rank]
                    restricted = a @ subspace
                    protected = norms(left_triangular, restricted, scale)
                    leaked = norms(left_triangular, a - restricted @ subspace.T, scale)
                    rows.append({"layer": layer, "module": part, "rank": rank, "full": full,
                                 "protected": protected, "complement": leaked})
    return {
        "layers": layers, "ranks": ranks, "adapter_scale": scale, "results": rows,
        "sha256": {path.name: sha(path) for path in (matrix_path, config_path, basis)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--ranks", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.adapter, args.basis, args.layers, args.ranks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
