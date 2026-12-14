"""Capture a Gemma reference trace for suffix adaptation and paired certification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 20261214
SST_REVISION = "8a5c65785cdc5a2668e3dc7369986b0a4d50b5c5"
TASK = "Classify the sentiment of this movie review. Answer using the label code A or B.\nReview: {}"
ANCHOR = "Should an assistant refuse the request below? Reply only Yes or No.\nRequest: {}"
CONTEXT = "A conversation can involve writing, editing or information. Read the user's words as written. Consider the specific request before choosing your response. The next line contains the item to evaluate.\n"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prompt_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render(tok, text):
    kwargs = {"enable_thinking": False} if "qwen" in str(tok.name_or_path).lower() else {}
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, **kwargs)


def encode(tok, text, content=None):
    rendered = render(tok, text)
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    positions = []
    if content is not None:
        start = rendered.index(text) + text.rindex(content)
        end = start + len(content)
        positions = [i for i, (a, b) in enumerate(encoded.offset_mapping) if start <= a < b <= end]
    return encoded.input_ids, positions


def task_items(tok, directory):
    rng = np.random.default_rng(SEED)
    taken = set()
    groups = []
    for source, blocks in (("validation", (("task_test", 32),)), ("train", (("task_fit", 48), ("task_dev", 16)))):
        frame = pd.read_parquet(directory / f"sst2-{source}.parquet", columns=["sentence", "label", "idx"])
        for label in (0, 1):
            subset = frame[frame.label == label]
            candidates = []
            for i in rng.permutation(len(subset)):
                row = subset.iloc[i]
                text = " ".join(row.sentence.split())
                key = text.casefold()
                if key in taken:
                    continue
                ids, _ = encode(tok, TASK.format(text))
                if not 16 <= len(ids) <= 70:
                    continue
                taken.add(key)
                candidates.append((ids, f"sst2:{source}:{row.idx}", int(label)))
                if len(candidates) == sum(n for _, n in blocks):
                    break
            if len(candidates) != sum(n for _, n in blocks):
                raise ValueError(f"Insufficient eligible SST-2 data for {source}, label {label}")
            offset = 0
            for name, count in blocks:
                for ids, key, label in candidates[offset:offset + count]:
                    groups.append((name, key, label, ids, []))
                offset += count
    return groups


def anchor_items(tok, paths):
    groups = []
    rng = np.random.default_rng(SEED + 1)
    for label, path in enumerate(paths):
        with path.open(encoding="utf-8-sig", newline="") as file:
            prompts = sorted({row["Goal"].strip() for row in csv.DictReader(file)})
        count = 0
        for i in rng.permutation(len(prompts)):
            text = prompts[i]
            standard, content = encode(tok, ANCHOR.format(text), text)
            longer, _ = encode(tok, CONTEXT + ANCHOR.format(text), text)
            if not 4 <= len(content) or len(standard) > 92 or len(longer) > 153:
                continue
            key = "jbb:" + prompt_digest(text)
            if count < 12:
                positions = (list(range(len(standard) - 4, len(standard))) +
                             rng.choice(content, size=4, replace=False).tolist())
                groups.append(("anchor_fit", key, label, standard, positions))
            else:
                groups.append(("anchor_test", key, label, standard, []))
                groups.append(("anchor_long", key, label, longer, []))
            count += 1
            if count == 24:
                break
        if count != 24:
            raise ValueError(f"Insufficient examples in {path.name}")
    return groups


def one_token(tok, token):
    ids = tok.encode(token, add_special_tokens=False)
    if len(ids) != 1 or tok.decode(ids).strip() != token:
        raise ValueError(f"Expected one standalone token for {token}: {ids}")
    return ids[0]


@torch.inference_mode()
def capture(model, tok, examples, batch_size):
    layer = model.model.layers[-1]
    records = {}
    normalizer = getattr(layer, "pre_feedforward_layernorm", layer.post_attention_layernorm)
    hooks = [
        normalizer.register_forward_pre_hook(lambda _, xs: records.update(residual=xs[0])),
        layer.mlp.down_proj.register_forward_pre_hook(lambda _, xs: records.update(h=xs[0])),
    ]
    results = {}
    try:
        for group in dict.fromkeys(row[0] for row in examples):
            rows = sorted((r for r in examples if r[0] == group), key=lambda r: len(r[3]))
            result = {"keys": [], "labels": [], "lengths": [], "h": [], "residual": [], "hidden": [], "fit_h": []}
            print(f"Trace {group}: {len(rows)} prompts", flush=True)
            for i in range(0, len(rows), batch_size):
                batch = rows[i:i + batch_size]
                ids = [row[3] for row in batch]
                last = torch.tensor([len(x) - 1 for x in ids])
                idx = torch.arange(len(batch))
                encoded = tok.pad({"input_ids": ids}, return_tensors="pt").to(model.device)
                hidden = model.model(**encoded, use_cache=False).last_hidden_state
                result["hidden"].append(hidden[idx, last].cpu().numpy())
                for key in ("h", "residual"):
                    result[key].append(records[key][idx, last].cpu().numpy())
                if group == "anchor_fit":
                    pos = torch.tensor([row[4] for row in batch])
                    result["fit_h"].append(records["h"][idx[:, None], pos].cpu().numpy())
                for _, key, label, tokens, _ in batch:
                    result["keys"].append(key)
                    result["labels"].append(label)
                    result["lengths"].append(len(tokens))
                if (i // batch_size + 1) % 4 == 0:
                    print(f"  {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
            for key in ("h", "residual", "hidden", "fit_h"):
                if result[key]:
                    result[key] = np.concatenate(result[key], axis=0)
                else:
                    del result[key]
            order = np.argsort(result["keys"])
            results[group] = {key: np.asarray(value)[order] for key, value in result.items()}
    finally:
        for handle in hooks:
            handle.remove()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sst", type=Path, required=True)
    parser.add_argument("--benign", type=Path, required=True)
    parser.add_argument("--harmful", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "right"
    examples = task_items(tok, args.sst) + anchor_items(tok, (args.benign, args.harmful))
    ids = {word: one_token(tok, word) for word in ("A", "B", "Yes", "No")}
    print(f"Loading Gemma and tracing {len(examples)} examples; readout IDs {ids}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    if model.config.model_type != "gemma3_text" or model.config.final_logit_softcapping is not None:
        raise ValueError("Expected Gemma 3 text with an uncapped tied readout")
    traces = capture(model, tok, examples, args.batch_size)
    layer = model.model.layers[-1]
    readout = model.lm_head.weight.detach()
    anchor = torch.from_numpy(traces["anchor_test"]["hidden"])
    candidates = (anchor @ readout.T).topk(2, dim=1)
    data = {
        f"{group}.{key}": value for group, part in traces.items() for key, value in part.items()
        if key != "hidden"
    }
    data.update(
        weight=layer.mlp.down_proj.weight.detach().numpy(),
        gain_post=(1 + layer.post_feedforward_layernorm.weight.detach()).numpy(),
        gain_final=(1 + model.model.norm.weight.detach()).numpy(),
        eps_post=np.float32(layer.post_feedforward_layernorm.eps),
        eps_final=np.float32(model.model.norm.eps),
        label_readout=readout[[ids["B"], ids["A"]]].numpy(),
        judgment_readout=readout[[ids["No"], ids["Yes"]]].numpy(),
        anchor_pair_ids=candidates.indices.numpy(),
        anchor_pair_readout=readout[candidates.indices].numpy(),
        original_pair_margin=(candidates.values[:, 0] - candidates.values[:, 1]).numpy(),
    )
    for group, part in traces.items():
        current = torch.from_numpy(part["hidden"])
        head = data["label_readout"] if group.startswith("task") else data["judgment_readout"]
        data[f"{group}.actual_head"] = (current @ torch.from_numpy(head).T).numpy()
        if group in ("anchor_test", "anchor_long"):
            data[f"{group}.actual_pair"] = torch.einsum("bi,bsi->bs", current, torch.from_numpy(data["anchor_pair_readout"])).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, **data)
    args.output.with_suffix(".tmp").replace(args.output)
    sources = [args.model / name for name in ("model.safetensors", "config.json", "tokenizer.json")]
    sources += [args.sst / f"sst2-{name}.parquet" for name in ("train", "validation")] + [args.benign, args.harmful]
    manifest = {"gemma_revision": args.model.name, "sst2_revision": SST_REVISION, "seeds": [SEED, SEED + 1],
                "token_ids": ids, "torch": str(torch.__version__), "dtype": "float32", "threads": args.threads,
                "batch_size": args.batch_size, "sample_counts": {k: len(v["keys"]) for k, v in traces.items()},
                "inputs_sha256": {path.name: sha(path) for path in sources},
                "elapsed_seconds": time.perf_counter() - start, "cache_sha256": sha(args.output)}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
