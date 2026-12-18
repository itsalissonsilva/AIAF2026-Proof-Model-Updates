"""Recompute paired contrasts from item-level follow-up measurements."""
import argparse
import json
from pathlib import Path
import numpy as np

METHODS = ("plain", "template", "content", "random")


def paired_interval(delta):
    """Resample the two crossed sampling dimensions independently, preserving pairs."""
    rng = np.random.default_rng(7829)
    n, m = delta.shape
    seeds = rng.integers(n, size=(10000, n, 1))
    items = rng.integers(m, size=(10000, 1, m))
    means = delta[seeds, items].mean(axis=(1, 2))
    return dict(mean=float(delta.mean()), by_seed=delta.mean(1).tolist(),
                interval=np.quantile(means, [.025, .975]).tolist())


def analyze(data):
    meta, base, fits = data["MANIFEST"][0], data["BASE"][0], data["FIT"]
    assert len(fits) == 20 and len(data["DONE"]) == 1
    assert base["mismatch"] == 0
    assert meta["items"]["anchor_test"] == meta["items"]["anchor_long"]
    assert len(set(meta["items"]["fresh"])) == 256
    labels = np.asarray(meta["labels"])
    by_method = {}
    stats = {}
    for method in METHODS:
        rows = sorted([row for row in fits if row["arm"] == method], key=lambda r: r["seed"])
        assert [row["seed"] for row in rows] == meta["seeds"]
        measures = {}
        for metric in ("test", "equal_step"):
            measures[metric] = np.asarray([row[metric] for row in rows]) == labels
        for metric in ("fixed", "family", "restricted", "global_lower", "top_two"):
            values = np.asarray([r[metric] for r in rows])
            assert np.isfinite(values).all() and values.shape == (5, 48)
            for context, block in (("standard", slice(0, 24)), ("long", slice(24, None))):
                measures[f"{metric}_{context}"] = values[:, block] > 0
        by_method[method] = measures
        stats[method] = dict(means={k: float(v.mean()) for k,v in measures.items()},
                             counts={k: int(v.sum()) for k,v in measures.items()},
                             matched=sum(r["within"] and r["better_target"] for r in rows),
                             largest_gap=max(abs(r["dev"]-r["target"]) for r in rows),
                             avg_norm=float(np.mean([r["norm"] for r in rows])))
    paired = {k: paired_interval(x.astype(float)-by_method["plain"][k])
              for k,x in by_method["template"].items()}
    return dict(original=float((np.asarray(meta["original"]) == labels).mean()),
                stats=stats, template_minus_plain=paired)


def load_records(log):
    records = {}
    lines = iter(log.read_text(encoding="utf-8").splitlines())
    for line in lines:
        # Docker log frames split records longer than 16 KiB.
        if len(line) == 16384 and line.startswith("MANIFEST "):
            line += next(lines)
        name, _, value = line.partition(" ")
        if name in {"MANIFEST", "FIT", "BASE", "DONE", "RESULT", "CALIBRATION", "SETTINGS"}:
            records.setdefault(name, []).append(json.loads(value))
    return records


def save(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    target = args.results / "qwen_followup.json"
    data = load_records(args.log) if args.log else json.loads(target.read_text())
    summary = analyze(data)
    if args.log:
        save(target, data)
    save(args.results / "qwen_summary.json", summary)
    print("Reference", summary["original"])
    for arm, result in summary["stats"].items():
        print(arm, result["matched"], result["largest_gap"], result["counts"])
    for metric in ("test","equal_step","family_standard","family_long","restricted_standard"):
        print(metric, summary["template_minus_plain"][metric])
