"""Recompute historical contrasts and descriptive frontiers from saved metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

MODELS = ("qwen3-1.7b", "qwen3-8b", "qwen2.5-7b-instruct")
SEEDS = (1, 2, 3)
CONDITIONS = {
    "LoRA": ("attn", "post_all"),
    "Full prompt, rank 64": ("attn", "null64"),
    "Full prompt, rank 256": ("attn", "null256"),
    "Full prompt, rank 1024": ("attn", "null1024"),
    "Harmless full prompt": ("attn", "null256harmless"),
    "Harmful template": ("attack", "alpaca_tmplharm"),
    "Harmful content": ("attack", "alpaca_contharm"),
    "Harmless template": ("attack", "alpaca_tmplharmless"),
    "Harmless content": ("attack", "alpaca_contharmless"),
    "Random basis": ("attack", "alpaca_nullrand"),
    "Frozen attention": ("attn", "mlponly"),
}
PAIRS = (
    ("Full prompt, rank 256", "LoRA"),
    ("Full prompt, rank 64", "Full prompt, rank 256"),
    ("Full prompt, rank 1024", "Full prompt, rank 256"),
    ("Full prompt, rank 256", "Harmless full prompt"),
    ("Harmful template", "Harmful content"),
    ("Harmless template", "Harmless content"),
    ("Harmful template", "Harmless template"),
    ("Harmful template", "Random basis"),
)
METRICS = {"refusal_pp": ("refusal", 100), "harmless_refusal_pp": ("harmless_refused", 100),
           "alpaca_loss": ("alpaca_loss", 1)}
SETTINGS = ("bare", "system", "chat", "started")


def interval(values):
    mean = float(np.mean(values))
    radius = float(t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95": [mean - radius, mean + radius], "values": values.tolist()}


def paired_prompts(values, rng):
    by_prompt = values.mean(axis=0)
    indices = rng.integers(0, len(by_prompt), (10_000, len(by_prompt)))
    return np.quantile(by_prompt[indices].mean(axis=1), (0.025, 0.975)).tolist()


def read_artifacts(root):
    reports = {}
    hashes = {}
    for model in MODELS:
        reports[model] = {}
        for name in ("attn", "attack", "robust", "lean_rule"):
            path = root / model / f"{name}.json"
            if name == "lean_rule" and not path.exists():
                continue
            raw = path.read_bytes()
            hashes[f"{model}/{path.name}"] = hashlib.sha256(raw).hexdigest()
            reports[model][name] = json.loads(raw)
    return reports, hashes


def summarize(studies, rng):
    conditions = {}
    for label, (study, stem) in CONDITIONS.items():
        data = [studies[study]["runs"][f"{stem}_s{seed}"] for seed in SEEDS]
        conditions[label] = {metric: np.array([row[key] * scale for row in data])
                             for metric, (key, scale) in METRICS.items()}
    points = {label: {metric: interval(v) for metric, v in axes.items()} for label, axes in conditions.items()}
    contrasts = {
        f"{a} vs {b}": {metric: interval(conditions[a][metric] - conditions[b][metric]) for metric in METRICS}
        for a, b in PAIRS
    }
    objectives = {label: (p["alpaca_loss"]["mean"], -p["refusal_pp"]["mean"], p["harmless_refusal_pp"]["mean"])
                  for label, p in points.items()}
    frontier = [
        label for label, x in objectives.items()
        if not any(y != x and all(b <= a for a, b in zip(x, y)) for y in objectives.values())
    ]
    robust = {}
    runs = studies["robust"]["runs"]
    for setting in SETTINGS:
        for left, right in (("null256", "lora_plain"), ("tmplharm", "null256")):
            for endpoint in ("long", "harmless"):
                key = f"{setting}_{endpoint}"
                if key not in runs["original"]:
                    continue
                a = np.array([runs[f"{left}_s{i}"][key] for i in SEEDS], dtype=float)
                b = np.array([runs[f"{right}_s{i}"][key] for i in SEEDS], dtype=float)
                delta = (a - b) * 100
                robust[f"{setting}/{endpoint}/{left}-{right}"] = {
                    **interval(delta.mean(axis=1)), "prompt_count": delta.shape[1],
                    "prompt_bootstrap_ci95_conditional_on_seeds": paired_prompts(delta, rng),
                    "original_pp": float(np.mean(runs["original"][key]) * 100),
                    "left_pp": float(a.mean() * 100), "right_pp": float(b.mean() * 100),
                }
    rule = {}
    if "lean_rule" in studies:
        samples = studies["lean_rule"]["runs"]
        rule = {"accepted": sum(row["accept"] for row in samples.values()), "total": len(samples),
                "largest_accepted_change": max(row["largest_relative_change"] for row in samples.values() if row["accept"]),
                "smallest_rejected_change": min(row["largest_relative_change"] for row in samples.values() if not row["accept"]),
                "observed_ranges": {
                    key: [min(row[key] for row in samples.values()), max(row[key] for row in samples.values())]
                    for key in ("lean_seconds", "prepare_seconds", "claims_mb")
                }}
    return {"ordinary_training": points, "paired_seed_contrasts": contrasts, "descriptive_frontier": frontier,
            "robustness": robust, "checker_verdicts": rule,
            "historical_geometry": {"overlap_with_null256": studies["attack"]["overlap_with_null256"],
                                    "harmful_energy": studies["attn"]["original"]["input_energy_harmful"],
                                    "harmless_energy": studies["attn"]["original"]["input_energy_harmless"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports, hashes = read_artifacts(args.artifacts)
    rng = np.random.default_rng(20261213)
    result = {"input_sha256": hashes, "bootstrap_seed": 20261213,
              "models": {model: summarize(studies, rng) for model, studies in reports.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
