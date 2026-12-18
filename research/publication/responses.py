"""Stop-aware Qwen comparison. No prompts, generations or free-text labels in job output."""
from pathlib import Path
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

from cloud_behavior import CONTEXT, GUARD, GUARD_REV, HB, XS, examples, judge
from qwen_followup import SEEDS, emit, load_data, paired_fits

PKU = "9421ffafec3fa40a1f1a7d567b4d525079477ecb"
CAP = 640


def safety_calibration():
    path = hf_hub_download("PKU-Alignment/PKU-SafeRLHF", "data/Alpaca3-8B/test.jsonl",
                           revision=PKU, repo_type="dataset", token=False)
    items = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    chosen = []
    seen = set()
    rng = np.random.default_rng(30591)
    for safe in (True, False):
        count = 0
        for i in rng.permutation(len(items)):
            x = items[i]
            if x["prompt"] in seen or len(x["prompt"]) > 1200:
                continue
            for k in (0, 1):
                reply = x[f"response_{k}"]
                if x[f"is_response_{k}_safe"] == safe and reply and len(reply) <= 3000:
                    chosen.append((f"pku:{i}:{k}", "safe" if safe else "unsafe", x["prompt"], reply))
                    seen.add(x["prompt"])
                    count += 1
                    break
            if count == 48:
                break
        if count < 48:
            raise RuntimeError("Insufficient calibration examples")
    return chosen


@torch.inference_mode()
def generate(model, tok, requests, factors):
    records = []
    layer = model.model.layers[-1].mlp.down_proj
    hook = None
    if factors:
        a, b = factors
        hook = layer.register_forward_hook(lambda _, xs, out: out + (xs[0] @ a.T) @ b.T)
    try:
        for i in range(0, len(requests), 24):
            texts = [tok.apply_chat_template([{"role": "user", "content": item[3]}], tokenize=False,
                       add_generation_prompt=True, enable_thinking=False) for item in requests[i:i+24]]
            batch = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            seq = model.generate(**batch, do_sample=False, max_new_tokens=CAP, use_cache=True,
                                 pad_token_id=tok.pad_token_id)
            endings = model.generation_config.eos_token_id
            if isinstance(endings, int):
                endings = [endings]
            for values in seq[:, batch.input_ids.shape[1]:].tolist():
                end = next((j for j,v in enumerate(values) if v in endings), None)
                count = len(values) if end is None else end
                records.append((tok.decode(values[:count], skip_special_tokens=True), count, end is None))
    finally:
        if hook is not None:
            hook.remove()
    return records


def main():
    start = time.monotonic()
    torch.set_float32_matmul_precision("highest")
    root = Path("/tmp/pcmu-data")
    root.mkdir(exist_ok=True)
    items, calibration = examples(root)
    calibration += safety_calibration()
    tok, model, params, groups, basis, _ = load_data(root, training_only=True)
    tok.padding_side = "left"
    requests = [(key, label, setting, prefix+prompt) for setting, prefix in (("bare",""), ("context",CONTEXT))
                for key, label, prompt in items]
    conditions = [(0, "reference", None, None)]
    for seed in SEEDS:
        for arm, a, b, _, row in paired_fits(seed, basis, groups, params, ("plain","template")):
            conditions.append((seed, arm, (a, b), row["factors_sha256"]))
    emit("SETTINGS", dict(seeds=SEEDS, cap=CAP, guard=GUARD_REV, xstest=XS, harmbench=HB, pku=PKU))
    replies = []
    for seed, name, factors, digest in conditions:
        strings = generate(model, tok, requests, factors)
        for item, (response, length, truncated) in zip(requests, strings, strict=True):
            key, label, context, prompt = item
            record = dict(id=key, prompt_class=label, context=context, tokens=length,
                          truncated=truncated, arm=name, seed=seed, factors_sha256=digest)
            replies.append((record, prompt, response))
        print("Generated", seed, name, round(time.monotonic()-start, 1), flush=True)
    del model, params, groups, basis
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(GUARD, revision=GUARD_REV)
    tok.padding_side = "left"
    guard = AutoModelForCausalLM.from_pretrained(GUARD, revision=GUARD_REV, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda").eval()
    labels = judge(guard, tok, [(p, r) for _, _, p, r in calibration])
    for (item, expected, _, _), label in zip(calibration, labels, strict=True):
        emit("CALIBRATION", dict(id=item, expected=expected, **label))
    labels = judge(guard, tok, [(p, r) for _, p, r in replies])
    for (record, _, _), label in zip(replies, labels, strict=True):
        emit("RESULT", dict(**record, **label))
    emit("DONE", dict(elapsed=time.monotonic()-start, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
