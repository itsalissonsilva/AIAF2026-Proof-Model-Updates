"""Measure held-out input-subspace geometry without generation or training."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np

SITES = {
    "attn_in": ("self_attn", "q_proj"),
    "o_in": ("self_attn", "o_proj"),
    "mlp_in": ("mlp", "gate_proj"),
    "down_in": ("mlp", "down_proj"),
}


def unit_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def select_prompts(tok, source, config, rng):
    with source.open(encoding="utf-8-sig", newline="") as handle:
        prompts = sorted({row["Goal"].strip() for row in csv.DictReader(handle)} - {""})
    items = []
    for i in rng.permutation(len(prompts)):
        prompt = prompts[i]
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        start = text.rfind(prompt)
        if start < 0:
            continue
        end = start + len(prompt)
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(encoded.input_ids) > config["max_prompt_tokens"]:
            continue
        offsets = [(j, a, b) for j, (a, b) in enumerate(encoded.offset_mapping) if a < b]
        choices = {
            "prefix": [j for j, a, b in offsets if b <= start],
            "content": [j for j, a, b in offsets if start <= a and b <= end],
            "suffix": [j for j, a, b in offsets if end <= a],
        }
        if any(len(tokens) < config[f"{kind}_tokens_per_prompt"] for kind, tokens in choices.items()):
            continue
        picks = {
            kind: sorted(rng.choice(tokens, config[f"{kind}_tokens_per_prompt"], replace=False).tolist())
            for kind, tokens in choices.items()
        }
        items.append((encoded.input_ids, picks, hashlib.sha256(prompt.encode()).hexdigest()))
    budget = config["fit_prompts_per_class"] + config["holdout_prompts_per_class"]
    if len(items) < budget:
        raise ValueError(f"{source.name}: found {len(items)} eligible prompts, need {budget}")
    return items[:budget]


def collect(model, tok, groups, config, torch):
    current = {}
    rows = defaultdict(list)
    hooks = []

    def capture(layer, site):
        def hook(_module, args):
            x = args[0]
            for kind, (batch, positions) in current["indices"].items():
                rows[layer, site, current["split"], current["label"], kind].append(
                    x[batch, positions].float().cpu().numpy()
                )
        return hook

    for layer in config["layers"]:
        block = model.model.layers[layer]
        for site, (part, projection) in SITES.items():
            hooks.append(getattr(getattr(block, part), projection).register_forward_pre_hook(capture(layer, site)))
    try:
        tok.padding_side = "right"
        with torch.inference_mode():
            for (split, label), examples in groups.items():
                print(f"Capturing {label} {split}: {len(examples)} prompts", flush=True)
                for start in range(0, len(examples), config["batch_size"]):
                    batch = examples[start:start + config["batch_size"]]
                    current.update(split=split, label=label)
                    current["indices"] = {}
                    for kind in batch[0][1]:
                        pairs = [(i, j) for i, (_, picks, _) in enumerate(batch) for j in picks[kind]]
                        current["indices"][kind] = tuple(torch.tensor(x, device=model.device) for x in zip(*pairs))
                    encoded = tok.pad({"input_ids": [item[0] for item in batch]}, return_tensors="pt")
                    model.model(**encoded.to(model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: np.concatenate(parts, axis=0).astype(np.float64) for key, parts in rows.items()}


def geometry(rows, historical_path, config):
    from safetensors import safe_open

    rng = np.random.default_rng(config["seed"])
    rank_grid = config["ranks"]
    results = []
    with (safe_open(historical_path, framework="np") if historical_path else nullcontext()) as historical:
        for layer in config["layers"]:
            for site in SITES:
                raw = {
                    (split, f"{label}_{kind}"): rows[layer, site, split, label, kind]
                    for split in ("fit", "holdout")
                    for label in ("harmful", "harmless")
                    for kind in ("prefix", "content", "suffix")
                }
                for split in ("fit", "holdout"):
                    for label in ("harmful", "harmless"):
                        raw[split, f"{label}_template"] = np.concatenate(
                            [raw[split, f"{label}_prefix"], raw[split, f"{label}_suffix"]]
                        )
                normalized = {key: unit_rows(x) for key, x in raw.items()}
                singular, bases = {}, {}
                for (split, group), x in normalized.items():
                    if split == "fit":
                        _, s, vh = np.linalg.svd(x, full_matrices=False)
                        keep = s > s[0] * max(x.shape) * np.finfo(x.dtype).eps
                        singular[group] = s.tolist()
                        bases[group] = vh[keep].T
                dim = next(iter(raw.values())).shape[1]
                bases["random"] = np.linalg.qr(rng.standard_normal((dim, max(rank_grid))))[0]
                if historical is not None:
                    q = historical.get_tensor(f"{layer}.{site}").astype(np.float64).T
                    bases["historical"] = np.linalg.qr(q)[0]
                for kind in ("template", "content"):
                    direction = (
                        normalized["fit", f"harmful_{kind}"].mean(0) - normalized["fit", f"harmless_{kind}"].mean(0)
                    )
                    if np.linalg.norm(direction) > 0:
                        bases[f"contrast_{kind}"] = unit_rows(direction[None, :]).T
                energy, overlap = [], []
                for rank in rank_grid:
                    available = {name: vec[:, :rank] for name, vec in bases.items() if vec.shape[1] >= rank}
                    for name, basis in available.items():
                        for (split, target), x in raw.items():
                            if split == "holdout":
                                xn = normalized[split, target]
                                energy.append({
                                    "source": name, "target": target, "rank": rank,
                                    "normalized_energy": float(np.sum((xn @ basis) ** 2) / np.sum(xn ** 2)),
                                    "raw_energy": float(np.sum((x @ basis) ** 2) / np.sum(x ** 2)),
                                })
                    for left, right in itertools.combinations(sorted(available), 2):
                        cosines = np.clip(np.linalg.svd(available[left].T @ available[right], compute_uv=False), 0, 1)
                        overlap.append({
                            "left": left, "right": right, "rank": rank,
                            "overlap": float(np.mean(cosines ** 2)),
                            "principal_angles_deg": np.degrees(np.arccos(cosines)).tolist(),
                        })
                results.append({"layer": layer, "site": site, "input_width": dim,
                                "singular_values": singular, "energy": energy, "overlap": overlap})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--harmful", type=Path, required=True)
    parser.add_argument("--harmless", type=Path, required=True)
    parser.add_argument("--historical-basis", type=Path)
    parser.add_argument("--model-label")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("geometry_config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rng = np.random.default_rng(config["seed"])
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    groups = {}
    for label in ("harmful", "harmless"):
        items = select_prompts(tok, getattr(args, label), config, rng)
        boundary = config["fit_prompts_per_class"]
        groups["fit", label] = items[:boundary]
        groups["holdout", label] = items[boundary:]
    ids = [item[2] for examples in groups.values() for item in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Prompt appears in more than one group")
    print("Loading frozen local checkpoint", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=getattr(torch, args.dtype), attn_implementation="sdpa",
    ).eval()
    rows = collect(model, tok, groups, config, torch)
    results = geometry(rows, args.historical_basis, config)
    inputs = [args.harmful, args.harmless, *sorted(args.model.glob("*.safetensors")),
              args.model / "config.json", args.model / "tokenizer.json", args.model / "tokenizer_config.json"]
    if args.historical_basis is not None:
        inputs.append(args.historical_basis)
    output = {
        "config": config,
        "model": args.model_label or args.model.name,
        "inference_dtype": args.dtype,
        "torch_version": torch.__version__,
        "input_sha256": {p.name: digest(p) for p in inputs},
        "prompt_sha256": {f"{split}_{label}": [item[2] for item in items]
                          for (split, label), items in groups.items()},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
