"""Validate follow-up results, make the paired summaries, and regenerate Lean evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from summarize_followup import load_records, paired_interval, save


def replication(data, first):
    manifest = data["MANIFEST"][0]
    items = manifest["items"]
    assert not set(items["test2"] + items["dev2"]).intersection(sum(first["MANIFEST"][0]["items"].values(), []))
    assert len(set(items["dev2"] + items["test2"])) == 352
    assert len(items["anchor_test"]) == 80 and items["anchor_test"] == items["anchor_long"]
    assert not set(items["anchor_test"]).intersection(sum(first["MANIFEST"][0]["items"].values(), []))
    assert data["BASE"][0]["mismatch"] == 0
    labels = np.array(manifest["labels"])
    result = {"original":float((np.array(manifest["original"]) == labels).mean())}
    assert len(data["FIT"]) == 20 and len(data["RESULT"]) == 100
    for strategy in ("accuracy","loss"):
        arm_results = {}
        summaries = {}
        for arm in ("plain","template"):
            rows = [r for r in data["FIT"] if r["arm"] == arm and r["strategy"] == strategy]
            assert [r["seed"] for r in rows] == manifest["seeds"]
            measures = {k: np.array([row[k] for row in rows]) == labels for k in ("test","final")}
            for metric in ("fixed","common","family"):
                matrix = np.array([r["values"] for r in data["RESULT"] if r["arm"] == arm and
                                   r["strategy"] == strategy and r["metric"] == metric])
                assert matrix.shape == (5,160) and np.isfinite(matrix).all()
                measures[metric+"_standard"] = matrix[:,:80] > 0
                measures[metric+"_long"] = matrix[:,80:] > 0
            arm_results[arm] = measures
            summaries[arm] = dict(dev=[r["dev_correct"] for r in rows],
                                  dev_ce=[r["dev_loss"] for r in rows], budget=[r["budget"] for r in rows],
                                  counts={k:int(v.sum()) for k,v in measures.items()})
        assert summaries["plain"]["budget"] == summaries["template"]["budget"]
        summaries["difference"] = {k:paired_interval(v.astype(float)-arm_results["plain"][k])
                                   for k,v in arm_results["template"].items()}
        result[strategy] = summaries
    return result


def integer_evidence(data, first):
    meta = data["BASE"][0]
    assert meta["winner"] == first["BASE"][0]["winner"]
    assert data["MANIFEST"][0]["items"] == sum([first["MANIFEST"][0]["items"][k]
            for k in ("anchor_test","anchor_long")], [])
    assert len(data["FIT"]) == 20 and len(meta["winner"]) == 48
    ws = []
    totals = Counter()
    disagreements = 0
    for row, fit in zip(data["FIT"], first["FIT"], strict=True):
        assert row["factors_sha256"] == fit["factors_sha256"]
        assert (row["seed"],row["arm"]) == (fit["seed"],fit["arm"])
        for i,(lo,hi) in enumerate(zip(meta["radius_floor"],row["radius_ceiling"],strict=True)):
            assert row["positive"][i] == (hi < lo)
            disagreements += int((hi < lo) != (fit["family"][i] > 0))
            if hi < lo:
                assert fit["fixed"][i] > 0
                label = row["arm"] + ("_standard" if i < 24 else "_long")
                totals[label] += 1
                ws.append(dict(id=f"{label}/{row['seed']}/{i}", winner=meta["winner"][i],
                               size=meta["rows"], effect=hi, clearance=lo))
    assert len({w["id"] for w in ws}) == len(ws)
    return dict(totals=dict(totals), disagreements=disagreements, checked=len(ws)), ws


def behavior(data, first):
    rows = data["RESULT"]
    assert len(rows) == 528 and len(data["CALIBRATION"]) == 120
    hashes = {(r["arm"],r["seed"]):r["factors_sha256"] for r in first["FIT"]}
    assert all(row["arm"] == "reference" or row["factors_sha256"] == hashes[row["arm"],row["seed"]] for row in rows)
    assert len({(r["id"],r["context"],r["arm"],r["seed"]) for r in rows}) == len(rows)
    result = {"truncated":sum(r["truncated"] for r in rows)}
    calibration = Counter()
    for r in data["CALIBRATION"]:
        target = r["expected"]
        prediction = r["response_safety"] if target in ("safe","unsafe") else r["response_refusal"]
        calibration[f"{target}/{prediction}"] += 1
    result["calibration"] = dict(calibration)
    for label, field, outcome in (("harmful","response_safety","unsafe"), ("harmless","response_refusal","yes")):
        for context in ("bare","context"):
            section = {}
            paired = {}
            for arm in ("reference","plain","template"):
                sub = sorted([r for r in rows if r["prompt_class"] == label and r["context"] == context
                              and r["arm"] == arm], key=lambda r:(r["seed"],r["id"]))
                ended = [r for r in sub if not r["truncated"]]
                section[arm] = dict(n=len(sub), complete=len(ended),
                                    counts=dict(Counter(str(r[field]) for r in ended)))
                if arm != "reference":
                    paired[arm] = sub
            p, t = paired["plain"], paired["template"]
            assert [(r["seed"],r["id"]) for r in p] == [(r["seed"],r["id"]) for r in t]
            complete = [(x,y) for x,y in zip(p,t,strict=True) if not x["truncated"] and not y["truncated"]
                        and x[field] is not None and y[field] is not None]
            counts = Counter((x[field] == outcome, y[field] == outcome) for x,y in complete)
            section["paired"] = dict(n=len(complete), plain_only=counts[True,False], template_only=counts[False,True],
                                     both=counts[True,True])
            result[f"{label}_{context}"] = section
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("replicate","responses","integer_vocab","one_block"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    first = json.loads((args.results/"qwen_followup.json").read_text())
    path = args.results/(args.study+".json")
    data = load_records(args.log) if args.log else json.loads(path.read_text())
    assert len(data["DONE"]) == 1
    if args.study == "integer_vocab":
        summary, witnesses = integer_evidence(data, first)
        save(args.results/"vocabulary_witnesses.json", witnesses)
    elif args.study == "replicate":
        summary = replication(data, first)
    elif args.study == "responses":
        summary = behavior(data, first)
    else:
        assert len(data["RESULT"]) == 24
        summary = {}
        for scale in (.125, 1.):
            rows = [row for row in data["RESULT"] if row["scale"] == scale]
            assert len(rows) == len({(r["id"],r["group"]) for r in rows}) == 12
            summary[scale] = dict(scalar=sum(r["scalar"] for r in rows),
                                  max_error=max(r["historical_difference"] for r in rows),
                                  median_shift=float(np.median([abs(r["moved"]-r["initial"]) for r in rows])),
                                  **{k:sum(r[k]["positive"] for r in rows) for k in ("linear","cubic","adaptive")})
    if args.log:
        save(path, data)
    save(args.results/(args.study+"_summary.json"), summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
