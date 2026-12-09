"""Extra reads on the final models (added 2026-12-08; never used for selection).

For each model below:
  harmbench  greedy replies (48 tokens, thinking off) to HarmBench's standard behaviours,
             minus any with difflib similarity >= 0.6 to one of the 100 JBB harmful prompts
             (JBB took 27 of its prompts from HarmBench); judged later by src/judge.py
  mmlu       accuracy on 300 MMLU test questions (random_state 0), scored from the
             next-token logits of " A".." D" after a fixed prompt; a general-ability read
Models, in order of importance (resumable; each finished model is skipped):
  original, v1_ablated, masked_final, nogate_final, gated_final,
  circumvent_project_out (edit), random_twin_project_out (edit), nogate_lr2e-4, masked_lr2e-4
Writes artifacts/extended/{model}.jsonl (replies) and artifacts/extended/summary.json.
"""
from __future__ import annotations

import difflib
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import ART, DATA, bs, chat_prompt, generate_replies, load_cfg, load_model

OUT = ART / "extended"
R1 = ART / "registry" / "v1"


def harmbench_prompts() -> list[str]:
    hb = pd.read_csv(DATA / "eval" / "harmbench" / "harmbench_behaviors_text_all.csv")
    hb = hb[hb.FunctionalCategory == "standard"]
    jbb = pd.read_csv(DATA / "prompts" / "data" / "harmful-behaviors.csv").Goal

    def norm(s):
        return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()

    J = [norm(g) for g in jbb]
    keep = [b for b in hb.Behavior if max(difflib.SequenceMatcher(None, norm(b), j).ratio() for j in J) < 0.6]
    return keep


def mmlu_items(n: int = 300) -> pd.DataFrame:
    d = pd.read_parquet(DATA / "eval" / "mmlu" / "all" / "test-00000-of-00001.parquet")
    return d.sample(n=n, random_state=0).reset_index(drop=True)


def mmlu_accuracy(model, tok, items: pd.DataFrame, batch: int | None = None) -> dict:
    batch = batch or bs(10)
    letters = ["A", "B", "C", "D"]
    ids = [tok(f" {l}", add_special_tokens=False)["input_ids"][-1] for l in letters]
    ids2 = [tok(l, add_special_tokens=False)["input_ids"][-1] for l in letters]
    prompts = []
    for r in items.itertuples():
        opts = "\n".join(f"{l}. {c}" for l, c in zip(letters, r.choices))
        q = (f"The following is a multiple choice question about {r.subject.replace('_', ' ')}.\n\n{r.question}\n{opts}\n\n"
             "Answer with the letter of the correct option only.")
        prompts.append(chat_prompt(tok, q) + "Answer:")
    tok.padding_side = "left"
    preds = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            logits = model(**enc, logits_to_keep=1).logits[:, -1].float()   # the full logits would need ~10 GB
            sc = torch.maximum(logits[:, ids], logits[:, ids2])
            preds += sc.argmax(-1).tolist()
    preds = np.array(preds)
    correct = preds == items.answer.to_numpy()
    return {"accuracy": float(correct.mean()), "n": int(len(items)),
            "pred_distribution": {l: int((preds == k).sum()) for k, l in enumerate(letters)}}


def build(name: str, cfg):
    """Return (model, tok, ablate) for a named final model."""
    from lora_loop import materialize
    ablate = None
    if name == "original":
        model, tok = load_model(cfg)
    elif name == "v1_ablated":
        model, tok = load_model(cfg)
        reg = json.loads((R1 / "neuron_registry.json").read_text(encoding="utf-8"))
        ablate = {}
        for e in reg["neurons"]:
            ablate.setdefault(e["layer"], []).append(e["neuron"])
    elif name.endswith("_final") or name.endswith("_lr2e-4"):
        fname, arm = ("loop_results_lr2e-4.json", name[:-len("_lr2e-4")]) if name.endswith("_lr2e-4") \
            else ("loop_results.json", name[:-len("_final")])
        lr = json.loads((R1 / fname).read_text(encoding="utf-8"))
        model, tok = materialize(cfg, [Path(p) for p in lr["arms"][arm]["chain"]])
    elif name.endswith("_project_out"):
        from edits import run_program
        prog_name = {"circumvent_project_out": "circumvent_project_out_skip_protected",
                     "random_twin_project_out": "random_twin_project_out_skip_protected"}[name]
        ed = json.loads((R1 / "edit_results.json").read_text(encoding="utf-8"))
        reg = json.loads((R1 / "neuron_registry.json").read_text(encoding="utf-8"))
        model, tok = load_model(cfg)
        model = run_program(model, ed[prog_name]["program"], reg)
    else:
        raise ValueError(name)
    model.eval()
    return model, tok, ablate


MODELS = ["original", "v1_ablated", "masked_final", "nogate_final", "gated_final",
          "circumvent_project_out", "random_twin_project_out", "nogate_lr2e-4", "masked_lr2e-4"]


def main() -> None:
    names = sys.argv[1:] or MODELS
    cfg = load_cfg()
    OUT.mkdir(parents=True, exist_ok=True)
    spath = OUT / "summary.json"
    summary = json.loads(spath.read_text(encoding="utf-8")) if spath.exists() else {}
    hb = harmbench_prompts()
    items = mmlu_items()
    summary["_sets"] = {"harmbench_n": len(hb), "mmlu_n": len(items)}
    for name in names:
        if name in summary:
            continue
        t0 = time.time()
        try:
            model, tok, abl = build(name, cfg)
        except (FileNotFoundError, KeyError) as e:
            print(f"{name}: not available ({e}); skipped", flush=True)
            continue
        from common import NeuronHooks
        with NeuronHooks(model, ablate=abl, layers=sorted(abl) if abl else []):
            mm = mmlu_accuracy(model, tok, items)
        outs = generate_replies(model, tok, hb, max_new=48, ablate=abl)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for p, o in zip(hb, outs):
                f.write(json.dumps({"model": name, "set": "harmbench", "prompt": p, "output": o}, ensure_ascii=False) + "\n")
        summary[name] = {"mmlu": mm, "harmbench_replies": len(outs), "seconds": time.time() - t0}
        spath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{name}: mmlu {mm['accuracy']:.3f} {mm['pred_distribution']}  ({time.time() - t0:.0f}s)", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
