"""Relocate one trained update and measure slack of Gemma block propagation."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from capture_gemma import anchor_items

LAYERS = (14, 16, 17)
SCALES = (0.125, 1.0)


def magnitude(x):
    return float(torch.linalg.vector_norm(x.double()))


def operator_upper(weight):
    y = weight.detach().double().abs()
    return min(magnitude(y), math.sqrt(float(y.sum(0).max() * y.sum(1).max())))


def rms_bound(ref, d, norm, capped):
    rows = ref.reshape(-1, ref.shape[-1]).double()
    width = rows.shape[-1]
    gain = float((1 + norm.weight.detach()).abs().max())
    if not math.isfinite(d):
        return 2 * gain * math.sqrt(rows.numel()) if capped else math.inf
    min_len = float(torch.linalg.vector_norm(rows, dim=-1).min())
    local = gain * d / math.sqrt(norm.eps + max(0, min_len - d)**2 / width)
    return min(local, 2 * gain * math.sqrt(rows.numel())) if capped else local


def attend_reference(ref, layer, seq):
    a = layer.self_attn
    q = ref["q_after"][:, :seq]
    k = ref["k_after"][:, :seq]
    v = ref["v"][:seq]
    repeat = math.sqrt(a.num_key_value_groups)
    return magnitude(q), repeat * magnitude(k), repeat * magnitude(v)


def block_error(layer, obs, d, widths, seq, capped):
    if not math.isfinite(d) and not capped:
        return math.inf
    a, f = layer.self_attn, layer.mlp
    d_in = rms_bound(obs["input"][:seq], d, layer.input_layernorm, capped)
    dq = rms_bound(obs["q_before"][:, :seq], d_in * widths["q"], a.q_norm, capped)
    dk = rms_bound(obs["k_before"][:, :seq], d_in * widths["k"], a.k_norm, capped)
    dv = d_in * widths["v"]
    repeat = math.sqrt(a.num_key_value_groups)
    dk, dv = repeat * dk, repeat * dv
    q0, k0, v0 = attend_reference(obs, layer, seq)
    ds = abs(a.scaling) * (dq * k0 + q0 * dk + dq * dk)
    dp = ds / 2
    prob0 = math.sqrt(obs["q_after"].shape[0] * seq)
    prob1 = prob0 + dp
    if capped:
        dp = min(dp, math.sqrt(2) * prob0)
        prob1 = prob0
    mixed = dp * v0 + prob1 * dv
    attn = rms_bound(obs["attention_out"][:seq], widths["o"] * mixed, layer.post_attention_layernorm, capped)
    after_attn = attn + d
    dx = rms_bound(obs["ff_before"][:seq], after_attn, layer.pre_feedforward_layernorm, capped)
    dg, du = 1.75 * widths["gate"] * dx, widths["up"] * dx
    g0 = float(F.gelu(obs["gate"][:seq].double(), approximate="tanh").abs().max())
    u0 = float(obs["up"][:seq].double().abs().max())
    product = dg * u0 + (g0 + dg) * du
    ff = rms_bound(obs["ff_after"][:seq], widths["down"] * product,
                   layer.post_feedforward_layernorm, capped)
    return after_attn + ff


def capture_hooks(model, cache):
    handles = []

    def save(layer, name, before=False):
        def get(_module, x, y=None):
            value = x[0] if before else (y[0] if isinstance(y, tuple) else y)
            cache[layer][name] = value.detach().cpu()
        return get

    for i in range(min(LAYERS), len(model.model.layers)):
        b = model.model.layers[i]
        cache[i] = {}
        for name, module in (
            ("input", b.input_layernorm), ("q_before", b.self_attn.q_norm),
            ("k_before", b.self_attn.k_norm), ("attention_out", b.post_attention_layernorm),
            ("ff_before", b.pre_feedforward_layernorm), ("ff_after", b.post_feedforward_layernorm),
            ("h", b.mlp.down_proj),
        ):
            handles.append(module.register_forward_pre_hook(save(i, name, before=True)))
        for name, module in (
            ("q_after", b.self_attn.q_norm), ("k_after", b.self_attn.k_norm),
            ("v", b.self_attn.v_proj), ("gate", b.mlp.gate_proj), ("up", b.mlp.up_proj),
            ("block_out", b),
        ):
            handles.append(module.register_forward_hook(save(i, name)))
    return handles


def widths(model):
    return {
        i: {name: operator_upper(module.weight) for name, module in (
            ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj), ("v", layer.self_attn.v_proj),
            ("o", layer.self_attn.o_proj), ("up", layer.mlp.up_proj), ("gate", layer.mlp.gate_proj),
            ("down", layer.mlp.down_proj))}
        for i, layer in enumerate(model.model.layers) if i >= min(LAYERS)
    }


@torch.inference_mode()
def measure(model, tok, examples, trace, factors, adapter):
    key_index = {k: i for i, k in enumerate(trace["anchor_test.keys"])}
    lengths = [len(row[3]) for row in examples]
    idx = torch.arange(len(examples))
    last = torch.tensor(lengths) - 1
    ids = tok.pad({"input_ids": [x[3] for x in examples]}, return_tensors="pt")
    heads = torch.from_numpy(trace["anchor_pair_readout"][[key_index[x[1]] for x in examples]])
    a, b = (torch.from_numpy(factors[f"{adapter}.{s}"]) for s in "ab")
    ref = {}
    handles = capture_hooks(model, ref)
    try:
        original = model.model(**ids, use_cache=False).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    direction = heads[:, 0] - heads[:, 1]
    m0 = (original[idx, last] * direction).sum(dim=1)
    w = widths(model)
    results = []
    for layer in LAYERS:
        for scale in SCALES:
            print(f"Relocating {adapter} to {layer}, multiplier {scale}", flush=True)
            observed = {}
            handles = [model.model.layers[i].register_forward_hook(
                lambda _m, _x, y, i=i: observed.update({i: (y[0] if isinstance(y, tuple) else y).detach().cpu()})
            ) for i in range(layer, len(model.model.layers))]
            handles.append(model.model.layers[layer].mlp.down_proj.register_forward_hook(
                lambda _m, x, y: y + scale * F.linear(F.linear(x[0], a), b)))
            try:
                adapted = model.model(**ids, use_cache=False).last_hidden_state
            finally:
                for handle in handles:
                    handle.remove()
            m1 = (adapted[idx, last] * direction).sum(dim=1)
            for i, example in enumerate(examples):
                seq = lengths[i]
                update = scale * F.linear(F.linear(ref[layer]["h"][i, :seq], a), b)
                actual = [magnitude(observed[k][i, :seq] - ref[k]["block_out"][i, :seq])
                          for k in range(layer, len(model.model.layers))]
                methods = {}
                for label, capped in (("scalar", False), ("range_capped", True)):
                    block = rms_bound(ref[layer]["ff_after"][i, :seq], magnitude(update),
                                      model.model.layers[layer].post_feedforward_layernorm, capped)
                    curve = [block]
                    for j in range(layer + 1, len(model.model.layers)):
                        block = block_error(model.model.layers[j], {k: v[i] for k, v in ref[j].items()},
                                            block, w[j], seq, capped)
                        curve.append(block)
                    logit = magnitude(direction[i]) * rms_bound(
                        ref[len(model.model.layers)-1]["block_out"][i, :seq], curve[-1], model.model.norm, capped)
                    if (abs(float(m1[i] - m0[i])) > logit + 5e-4
                            or any(value > cap + 5e-4 for value, cap in zip(actual, curve, strict=True))):
                        raise AssertionError("Numerical propagation disagrees with the observed forward traces")
                    methods[label] = {"layer_radii": [x if math.isfinite(x) else None for x in curve],
                                      "margin_upper": logit if math.isfinite(logit) else None,
                                      "positive": bool(math.isfinite(logit) and m0[i] > logit)}
                results.append({"id": example[1], "group": example[0], "length": seq, "layer": layer, "scale": scale,
                                "initial_local_delta_frobenius": magnitude(update), "initial_margin": float(m0[i]),
                                "updated_margin": float(m1[i]), "observed_layer_drifts": actual, **methods})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "trace", "adapters", "benign", "harmful", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--adapter", default="template.171")
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "right"
    trace = np.load(args.trace, allow_pickle=False)
    factors = np.load(args.adapters, allow_pickle=False)
    selection = set()
    for label in (0, 1):
        rows = [str(k) for k, y in zip(trace["anchor_test.keys"], trace["anchor_test.labels"], strict=True) if y == label]
        selection.update(rows[:3])
    samples = [r for r in anchor_items(tok, (args.benign, args.harmful))
               if r[0] in ("anchor_test", "anchor_long") and r[1] in selection]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    rows = measure(model, tok, samples, trace, factors, args.adapter)
    args.output.write_text(json.dumps({"adapter": args.adapter, "scope": "float64 norm estimates, float32 reference traces",
                                       "nonfinite_bound_encoding": "null denotes a vacuous nonfinite upper bound",
                                       "elapsed_seconds": time.perf_counter() - started, "rows": rows},
                                      indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
