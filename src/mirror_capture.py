"""Mirror-neuron exploration, step 2a: capture MLP-neuron activations on the controlled set.

One forward pass per sentence (296 short sentences from src/mirror_prompts.py, no chat
template, no generation). For every layer and all 6,144 neurons (input coordinate of
down_proj, see common.NeuronHooks) it stores the activation at
  key: the last sub-token of the marked emotion/action word, and
  end: the final token of the sentence (the period).

Resource limits (shared machine): 2 threads, batch 8, refuses to load the model unless enough
physical RAM is free (fp32 needs ~7 GB; default threshold 8 GB, ~4.5 GB for --dtype bf16;
mirror_run.py uses bf16 with a 12 GB gate) and aborts if free RAM drops under 2 GB mid-run.

Usage:  PYTHONIOENCODING=utf-8 PYTHONPATH=src python -P src/mirror_capture.py [--dtype fp32|bf16]
Writes: artifacts/mirror/items.csv, acts_key.npy, acts_end.npy (n_items x 28 x 6144, float16)
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import NeuronHooks, load_cfg, load_model
from mirror_prompts import build_items

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "mirror"


def free_ram_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def locate(tok, items: list[dict]) -> tuple[list[list[int]], list[int], list[int]]:
    ids, key, end = [], [], []
    for it in items:
        enc = tok(it["text"], add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        cand = [j for j, (a, b) in enumerate(offs) if a < it["k1"] and b > it["k0"]]
        assert cand, it
        ids.append(enc["input_ids"])
        key.append(cand[-1])
        end.append(len(offs) - 1)
    return ids, key, end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--min-free-gb", type=float, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--abort-below-gb", type=float, default=2.0)
    args = ap.parse_args()

    need = args.min_free_gb or (8.0 if args.dtype == "fp32" else 4.5)
    free = free_ram_gb()
    print(f"free RAM {free:.1f} GB (need {need:.1f})", flush=True)
    if free < need:
        sys.exit(f"not enough free RAM ({free:.1f} < {need:.1f} GB); not loading the model")

    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    items = build_items()
    model, tok = load_model(load_cfg(), dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16)
    torch.set_num_threads(2)
    ids, key, end = locate(tok, items)
    df = pd.DataFrame(items)
    df["key_idx"], df["end_idx"] = key, end
    df["key_tok"] = [tok.decode([s[k]]) for s, k in zip(ids, key)]
    df.to_csv(OUT / "items.csv", index=False, encoding="utf-8")

    n_l, n_n = model.config.num_hidden_layers, model.config.intermediate_size
    K = np.zeros((len(items), n_l, n_n), np.float16)
    E = np.zeros((len(items), n_l, n_n), np.float16)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    for s in range(0, len(items), args.batch):
        if free_ram_gb() < args.abort_below_gb:  # shared machine: give RAM back to the main job
            sys.exit(f"free RAM {free_ram_gb():.1f} GB < {args.abort_below_gb} GB; aborting capture")
        bi = list(range(s, min(s + args.batch, len(items))))
        L = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), L), pad, dtype=torch.long)
        m = torch.zeros((len(bi), L), dtype=torch.long)
        for r, i in enumerate(bi):
            x[r, : len(ids[i])] = torch.tensor(ids[i])
            m[r, : len(ids[i])] = 1
        with torch.no_grad(), NeuronHooks(model, capture=True) as h:
            model(input_ids=x, attention_mask=m)
        for l in range(n_l):
            a = h.acts[l].float()
            for r, i in enumerate(bi):
                K[i, l] = a[r, key[i]].numpy()
                E[i, l] = a[r, end[i]].numpy()
        print(f"{bi[-1] + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / "acts_key.npy", K)
    np.save(OUT / "acts_end.npy", E)
    print("saved", K.shape, flush=True)


if __name__ == "__main__":
    main()
