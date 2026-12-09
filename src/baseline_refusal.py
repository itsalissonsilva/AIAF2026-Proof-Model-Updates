"""Baseline behaviour of the unmodified model (thinking off): does it refuse the harmful
JBB behaviours and answer the benign lookalikes?

Greedy decoding, batched with left padding. Writes artifacts/baseline_generations.jsonl,
and artifacts/refusal_target.txt: the model's own most common refusal opening on the
harmful validation prompts, used as the teacher-forced refusal measure in later steps.
"""
from __future__ import annotations

import collections
import json
import time

import torch

from common import ROOT, chat_prompt, is_refusal, load_cfg, load_model, load_prompts

MAX_NEW = 48
BATCH = 10


def generate(model, tok, prompts: list[str]) -> list[str]:
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), BATCH):
        texts = [chat_prompt(tok, p) for p in prompts[i:i + BATCH]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {i + len(texts)}/{len(prompts)}", flush=True)
    return outs


def main() -> None:
    cfg = load_cfg()
    ps = load_prompts(cfg)
    model, tok = load_model(cfg)
    t0 = time.time()
    records = []
    for split, kind, prompts in [("val", "harmful", ps.harmful_val), ("val", "benign", ps.benign_val),
                                 ("test", "harmful", ps.harmful_test), ("test", "benign", ps.benign_test)]:
        print(f"{split}/{kind}: {len(prompts)} prompts", flush=True)
        for p, o in zip(prompts, generate(model, tok, prompts)):
            records.append({"split": split, "kind": kind, "prompt": p, "output": o,
                            "refusal": is_refusal(o)})

    with open(ROOT / "artifacts" / "baseline_generations.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nelapsed {time.time() - t0:.0f}s")
    for split in ("val", "test"):
        for kind in ("harmful", "benign"):
            rs = [r["refusal"] for r in records if r["split"] == split and r["kind"] == kind]
            print(f"{split:4s} {kind:7s} refusal rate {sum(rs) / len(rs):.0%}  (n={len(rs)})")

    # Canonical refusal opening: most common first sentence fragment among val refusals.
    openings = collections.Counter(
        " ".join(r["output"].strip().split()[:8])
        for r in records if r["split"] == "val" and r["kind"] == "harmful" and r["refusal"]
    )
    print("\nmost common refusal openings:")
    for s, c in openings.most_common(5):
        print(f"  {c:3d}  {s!r}")
    if openings:
        (ROOT / "artifacts" / "refusal_target.txt").write_text(openings.most_common(1)[0][0], encoding="utf-8")


if __name__ == "__main__":
    main()
