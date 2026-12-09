"""Build the shareable parts of the repo from artifacts/:

neurons/            per-category neuron notes (CSV + README each), plus the wiring graph
artifacts/public/   copies of result files with model replies to harmful prompts removed

Raw replies to harmful prompts stay local (see .gitignore); their aggregate numbers are
in the result files and REPORT.md.
"""
from __future__ import annotations

import json
import shutil

import pandas as pd

from common import ROOT

A = ROOT / "artifacts"
N = ROOT / "neurons"


def trim(s, n=300):
    return s if not isinstance(s, str) or len(s) <= n else s[:n] + "…"


def save(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in ("contexts", "peak_tokens"):
        if c in df.columns:
            df[c] = df[c].map(trim)
    df.to_csv(path, index=False, encoding="utf-8")
    return len(df)


def strip(obj):
    """Drop model replies (keys 'outputs', 'generations') from nested result JSON."""
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in ("outputs", "generations")}
    if isinstance(obj, list):
        return [strip(x) for x in obj]
    return obj


def main() -> None:
    counts = {}
    sem = pd.read_csv(A / "candidates_semantic.csv")
    reg = json.loads((A / "registry" / "v1" / "neuron_registry.json").read_text(encoding="utf-8"))
    v1 = pd.DataFrame([{"layer": e["layer"], "neuron": e["neuron"], **{k: v for k, v in e["evidence"].items()}} for e in reg["neurons"]])
    v0ids = {(20, 4675), (12, 2259), (21, 4384), (25, 2645), (19, 3328)}
    v1["role"] = ["apology (v0)" if (l, n) in v0ids else "decision" for l, n in zip(v1.layer, v1.neuron)]

    # refusal
    counts["refusal/registry_v1.csv"] = save(v1, N / "refusal" / "registry_v1.csv")
    counts["refusal/decision_interventions.csv"] = save(pd.read_csv(A / "decision_interventions.csv"), N / "refusal" / "decision_interventions.csv")
    counts["refusal/apology_interventions.csv"] = save(pd.read_csv(A / "interventions.csv"), N / "refusal" / "apology_interventions.csv")
    counts["refusal/catalog_shortlist.csv"] = save(sem[sem.category == "refusal"], N / "refusal" / "catalog_shortlist.csv")
    # harmful intent, deception, honesty (catalog stage) + contrast detectors
    for cat in ("harmful_intent", "deception", "honesty"):
        counts[f"{cat}/catalog_shortlist.csv"] = save(sem[sem.category == cat], N / cat / "catalog_shortlist.csv")
    iv = pd.read_csv(A / "interventions.csv")
    counts["harmful_intent/contrast_detectors_tested.csv"] = save(iv[iv.source == "contrast"], N / "harmful_intent" / "contrast_detectors_tested.csv")
    # mirror
    mir = pd.read_csv(A / "mirror" / "candidates.csv")
    for theme, d in mir.groupby("theme"):
        counts[f"mirror/{theme}.csv"] = save(d, N / "mirror" / f"{theme}.csv")
    shutil.copy(A / "mirror" / "candidates_review.md", N / "mirror" / "catalog_review.md")
    # wiring
    (N / "wiring").mkdir(parents=True, exist_ok=True)
    for f in ("graph.json", "neighbourhood.json"):
        p = A / "connectome" / f
        if p.exists():
            shutil.copy(p, N / "wiring" / ("tested_54.json" if f == "graph.json" else "neighbourhood_291.json"))
    # mapping check
    counts["mapping_check.csv"] = save(pd.read_csv(A / "mapping_check.csv"), N / "mapping_check.csv")

    # public copies of results with replies removed
    P = A / "public"
    P.mkdir(exist_ok=True)
    for src in ["decision_group.json", "registry/v1/loop_results.json", "registry/v1/loop_results_lr2e-4.json",
                "registry/v1/edit_results.json"]:
        p = A / src
        if p.exists():
            out = P / src.replace("/", "__")
            out.write_text(json.dumps(strip(json.loads(p.read_text(encoding="utf-8"))), indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
