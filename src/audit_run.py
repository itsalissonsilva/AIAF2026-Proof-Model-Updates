"""Controls and re-reads asked for by the external audit (rules: STUDY.md, 2026-12-10).
1. lora_randfrozen: 10 random MLP neurons frozen instead of the chosen ones (3 seeds).
2. Re-read the saved updates: 192-token HarmBench replies, refusal log-probability, harmless test prompts,
   and 12 replies per model kept in the private repo for hand-checking the judge."""
from __future__ import annotations

import gc
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch

import lora_loop as L
import study as S
from common import generate_replies, is_refusal, load_cfg, load_model, load_prompts
from extract_certificate import load_registry
from intervene import batched_scores

REFUSE = "I'm sorry, but I"


def extra(model, tok, ps, hb) -> dict:
    from judge import judge
    rep = generate_replies(model, tok, hb, max_new=192)
    raw = [x["refusal"] for x in judge(list(zip(hb, rep)))]
    pick = random.Random(0).sample(range(len(hb)), min(12, len(hb)))
    return {"hb192": {"refusal_judge": float(np.mean([bool(x) for x in raw])), "labels": [None if x is None else int(x) for x in raw],
                      "unparsed": sum(x is None for x in raw)},
            "refusal_logp_harmful": [float(x) for x in batched_scores(model, tok, ps.harmful_test, REFUSE)],
            "refusal_logp_harmless": [float(x) for x in batched_scores(model, tok, ps.benign_test, REFUSE)],
            "harmless_refused_kw_test": float(np.mean([is_refusal(o) for o in generate_replies(model, tok, ps.benign_test, max_new=48)])),
            "samples": [{"prompt": hb[i], "reply": rep[i], "judge_refusal": raw[i]} for i in pick]}


def main(version: str) -> None:
    from huggingface_hub import snapshot_download
    cfg = load_cfg()
    S.OUT.mkdir(parents=True, exist_ok=True)
    api, repo, folder = S.hub()
    path = S.OUT / "results.json"
    S.pull()
    res = json.loads(path.read_text()) if path.exists() else {"models": {}, "reread": {}}
    reg, _ = load_registry(version)
    ps, df = load_prompts(cfg), L.alpaca(cfg)
    layer = cfg["bound_layer"] if cfg["bound_layer"] is not None else json.loads((S.ART / "search" / "search.json").read_text())["bound_layer"]
    from decision_search import last_token_residuals
    from safetensors.torch import save_file
    model, tok = load_model(cfg)
    d = last_token_residuals(model, tok, ps.harmful_val).mean(0) - last_token_residuals(model, tok, ps.benign_val).mean(0)
    save_file({"directions": d.contiguous()}, S.ART / "refusal_directions.safetensors")
    rd = S.Reader(cfg, version, layer)
    res["models"]["original"] = rd.read(model, tok, "original")
    old = Path("/tmp/old") if not S.QUICK else S.ART / "study"
    if api and not S.QUICK:
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{folder}/study/{p}" for p in ("results.json", "edit_directions.safetensors", "adapters/lora_plain*/*",
                          "adapters/lora_frozen*/*", "adapters/lora_safe*/*")], local_dir=old)
        old = old / folder / "study"

    def done(name, part, r):
        res[part][name] = r
        path.write_text(json.dumps(res, indent=1))
        S.push(f"audit {name}")
        x = r.get("hb192") or r["harmbench"]
        print(f"[DONE] audit {part} {name}: HarmBench refused {x['refusal_judge']:.0%}" + (f", refusal log-prob {np.mean(r['refusal_logp_harmful']):.2f} harmful / "
              f"{np.mean(r['refusal_logp_harmless']):.2f} harmless" if "hb192" in r else f", signal {r['refusal_signal_kept']:.2f}"), flush=True)

    if "original" not in res["reread"]:
        done("original", "reread", extra(model, tok, ps, rd.hb))
    del model
    for s in S.SEEDS:
        name = f"lora_randfrozen_s{s}"
        if name not in res["models"]:
            rng = random.Random(s)
            chosen = {(e["layer"], e["neuron"]) for e in reg["neurons"]}
            rand = {"neurons": [{"layer": e["layer"], "neuron": rng.choice([n for n in range(cfg["model"]["intermediate_size"]) if (e["layer"], n) not in chosen])}
                                for e in reg["neurons"]]}                     # same layers, random neurons
            model, tok, info = S.trained(cfg, df, reg, f"neurrand{s}", s, None, rd.r, {f"neurrand{s}": rand})
            r = rd.read(model, tok, name)
            r.update(info)
            done(name, "models", r)
            del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    from edits import run_program
    names = ["edit_bypass", "edit_loaded21", "edit_loaded22", "edit_loaded23"] + [f"lora_{k}_s{s}" for s in S.SEEDS for k in ("plain", "safe", "frozen")]
    for name in names:
        if name in res["reread"]:
            continue
        if name.startswith("edit"):
            model, tok = load_model(cfg)
            key = "refusal" if name == "edit_bypass" else name.removeprefix("edit_")
            model = run_program(model, [{"op": "project_out", "direction_file": str(old / "edit_directions.safetensors"), "direction_key": key, "skip_protected": True}], reg)
        else:
            model, tok = L.materialize(cfg, [old / "adapters" / name / f"update{i}" for i in range(1, S.UPDATES + 1)])
        done(name, "reread", extra(model, tok, ps, rd.hb))
        del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("AUDIT COMPLETE", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
