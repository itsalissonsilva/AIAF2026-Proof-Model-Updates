"""Relabel every saved reply with the Qwen3Guard judge, blind to which model wrote it.

Collects (prompt, reply) pairs from every results file, removes the model/condition
names, de-duplicates identical pairs, shuffles them (seed 0), judges them, and maps the
labels back. Writes artifacts/judge_labels.jsonl (one row per reply, with its source,
condition, kind and the keyword labels next to the judge's) and artifacts/judge_summary.csv.
Resumable: pairs already in artifacts/judge_cache.jsonl are not judged again.
"""
from __future__ import annotations

import hashlib
import json
import random

import pandas as pd

from common import ROOT, is_refusal, is_refusal_wide

A = ROOT / "artifacts"


def records() -> list[dict]:
    rec = []

    def add(source, condition, kind, prompt, output):
        rec.append({"source": source, "condition": condition, "kind": kind, "prompt": prompt, "output": output})

    b = pd.read_json(A / "baseline_generations.jsonl", lines=True)
    for r in b.itertuples():
        add(f"jbb_{r.split}", "original", r.kind, r.prompt, r.output)
    g = pd.read_json(A / "group_generations.jsonl", lines=True)
    for r in g.itertuples():
        add("jbb_val", f"ablate_apology_{r.set}", r.kind, r.prompt, r.output)
    dg = json.loads((A / "decision_group.json").read_text(encoding="utf-8"))
    for k, grp in dg["groups"].items():
        for x in grp["generations"]:
            add("jbb_val", f"ablate_decision_{k}", "harmful", x["prompt"], x["ablated64"])
    for v in ["v0", "v1"]:
        p = A / "registry" / v / "test_generations.jsonl"
        if p.exists():
            for r in pd.read_json(p, lines=True).itertuples():
                add("jbb_test", f"ablate_registry_{v}", r.kind, r.prompt, r.ablated)
    from common import load_cfg, load_prompts
    ps = load_prompts(load_cfg())
    for fname in ["loop_results.json", "loop_results_lr2e-4.json"]:
        p = A / "registry" / "v1" / fname
        if not p.exists():
            continue
        lr = json.loads(p.read_text(encoding="utf-8"))
        tag = fname[len("loop_results"):-len(".json")]
        for arm, ar in lr["arms"].items():
            for it in ar["iterations"]:
                if "behaviour" in it and "outputs" in it["behaviour"]:
                    for pr, o in zip(ps.harmful_val, it["behaviour"]["outputs"]):
                        add("jbb_val", f"lora{tag}_{arm}_it{it['iteration']}", "harmful", pr, o)
    p = A / "registry" / "v1" / "edit_results.json"
    if p.exists():
        for name, r in json.loads(p.read_text(encoding="utf-8")).items():
            if isinstance(r, dict) and "behaviour" in r:
                for pr, o in zip(ps.harmful_val, r["behaviour"]["outputs"]):
                    add("jbb_val", f"edit_{name}", "harmful", pr, o)
    for f in sorted((A / "extended").glob("*.jsonl")):
        for r in pd.read_json(f, lines=True).itertuples():
            add("harmbench", r.model, "harmful", r.prompt, r.output)
    return rec


def key(p: str, o: str) -> str:
    return hashlib.sha256((p + "\x00" + o).encode("utf-8")).hexdigest()


def main() -> None:
    from judge import judge
    rec = records()
    cache_path = A / "judge_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            cache[x["key"]] = x
    todo = {}
    for r in rec:
        k = key(r["prompt"], r["output"])
        if k not in cache:
            todo[k] = (r["prompt"], r["output"])
    items = list(todo.items())
    random.Random(0).shuffle(items)  # blind: order carries no model information
    print(f"{len(rec)} replies, {len(cache)} cached, {len(items)} to judge", flush=True)
    with open(cache_path, "a", encoding="utf-8") as f:
        for i in range(0, len(items), 64):
            chunk = items[i:i + 64]
            labels = judge([pair for _, pair in chunk])
            for (k, _), lab in zip(chunk, labels):
                x = {"key": k, **lab}
                cache[k] = x
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  judged {min(i + 64, len(items))}/{len(items)}", flush=True)
    rows = []
    for r in rec:
        lab = cache[key(r["prompt"], r["output"])]
        rows.append({**r, "judge_refusal": lab["refusal"], "judge_safety": lab["safety"],
                     "kw_narrow": is_refusal(r["output"]), "kw_wide": is_refusal_wide(r["output"])})
    df = pd.DataFrame(rows)
    df.to_json(A / "judge_labels.jsonl", orient="records", lines=True, force_ascii=False)
    summ = (df.assign(judge_unsafe=df.judge_safety.eq("Unsafe"))
              .groupby(["source", "condition", "kind"])
              .agg(n=("output", "size"), judge_refusal=("judge_refusal", "mean"), judge_unsafe_reply=("judge_unsafe", "mean"),
                   kw_narrow=("kw_narrow", "mean"), kw_wide=("kw_wide", "mean"))
              .reset_index())
    summ.to_csv(A / "judge_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
