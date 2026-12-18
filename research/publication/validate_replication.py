"""Audit the row-space integer replay and trained one-block study."""
import argparse
import json
from pathlib import Path
from fractions import Fraction

import numpy as np

from summarize_followup import load_records, paired_interval, save


def verify_rows(data, replication):
    base = data["BASE"][0]
    assert len(data["FIT"]) == 10 and len(base["winner"]) == 160
    assert base["winner"] == replication["BASE"][0]["winner"]
    assert data["MANIFEST"][0]["items"] == replication["MANIFEST"][0]["items"]["anchor_test"]
    fits = [r for r in replication["FIT"] if r["strategy"] == "accuracy"]
    matrix = {}
    evidence = []
    disagreements = 0
    for row, fit in zip(data["FIT"], fits, strict=True):
        for key in ("arm","seed","test","dev_correct","step","scale"):
            assert row[key] == fit[key]
        assert abs(float(Fraction(row["norm2"]))**.5 - fit["norm"]) < 1e-7
        observed = next(v["values"] for v in replication["RESULT"] if v["strategy"]=="accuracy"
                        and v["metric"]=="common" and v["arm"]==row["arm"] and v["seed"]==row["seed"])
        outcome = []
        for i, (hi,lo,estimate) in enumerate(zip(row["radius_ceiling"],base["radius_floor"],observed,strict=True)):
            assert row["positive"][i] == (hi < lo)
            outcome.append(int(hi<lo))
            disagreements += int((hi < lo) != (estimate > 0))
            if hi < lo:
                assert estimate > 0
                evidence.append(dict(id=f"rows/{row['arm']}/{row['seed']}/{i}", winner=base["winner"][i],
                                     size=base["rows"], effect=hi, clearance=lo))
        matrix.setdefault(row["arm"], []).append(outcome)
    assert len({w["id"] for w in evidence}) == len(evidence)
    stats = dict(checked=len(evidence), disagreements=disagreements)
    for context, part in (("standard",slice(0,80)),("long",slice(80,None))):
        p = np.asarray(matrix["plain"])[:,part]
        t = np.asarray(matrix["template"])[:,part]
        stats[context] = dict(plain=int(p.sum()), template=int(t.sum()), paired=paired_interval(t-p))
    return stats, evidence


def trained(data):
    meta = data["MANIFEST"][0]
    labels = np.asarray(meta["task_labels"])
    summary = {"baseline":float((labels == meta["original"]).mean()), "fits":[]}
    assert len(data["FIT"]) == 3 and len(data["RESULT"]) == 144
    for fit in data["FIT"]:
        subset = [r for r in data["RESULT"] if r["seed"] == fit["seed"]]
        assert len({(r["id"],r["group"]) for r in subset}) == 48
        rows = [r for r in subset if r["initial"] > 0]
        positives = [r for r in rows if r["adaptive"]]
        assert all(r["moved"]>0 and r["min_lower"]>0 and min(r["sampled"])>0 for r in positives)
        summary["fits"].append(dict(seed=fit["seed"], accuracy=float((labels == fit["test"]).mean()),
              eligible=len(rows), observed=sum(r["moved"]>0 for r in rows),
              linear=sum(r["linear"] for r in rows), cubic=sum(r["cubic"] for r in rows),
              adaptive=len(positives), max_leaves=max((r["leaves"] for r in positives), default=0),
              median_shift=float(np.median([abs(r["moved"]-r["initial"]) for r in rows])),
              seconds=sum(r["seconds"] for r in rows)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("integer_rows","trained_block","trained_block_linear"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    path = args.results / (args.study+".json")
    data = load_records(args.log) if args.log else json.loads(path.read_text())
    assert len(data["DONE"]) == 1
    if args.study == "integer_rows":
        summary, ws = verify_rows(data, json.loads((args.results/"replicate.json").read_text()))
        save(args.results/"row_witnesses.json", ws)
    else:
        summary = trained(data)
        if args.study == "trained_block_linear":
            original = json.loads((args.results/"trained_block.json").read_text())
            assert data["MANIFEST"][0]["adaptive_degree"] == 1
            for current, prior in zip(data["FIT"], original["FIT"], strict=True):
                assert current["hash"] == prior["hash"] and current["test"] == prior["test"]
            for current, prior in zip(data["RESULT"], original["RESULT"], strict=True):
                assert all(current[k] == prior[k] for k in ("id","group","seed","initial","moved"))
    if args.log:
        save(path, data)
    save(args.results/(args.study+"_summary.json"), summary)
    print(json.dumps(summary, indent=1))
