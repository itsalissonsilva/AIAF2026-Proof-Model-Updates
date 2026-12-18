"""Scale a real down-projection update through Gemma's last active attention block."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from capture_gemma import anchor_items, sha
from trace_polynomial import Jet, SplitRequired, through_block


def bound(case, layer, final_gain, scale, degree, max_depth):
    base, residual, perturbation, cos, sin, direction = case
    stack = [(0., scale, 0)]
    leaves = []
    while stack:
        left, right, depth = stack.pop()
        try:
            z = Jet.segment(base, perturbation, left, right, degree)
            changed = z.rms(layer[0].post_feedforward_layernorm) + residual
            hidden = through_block(changed, layer[1], cos, sin)
            m = hidden.linear((direction * final_gain)[None, :])
            lower = float(m.c[0] - m.radius())
            if np.isfinite(lower) and lower > 0:
                leaves.append(dict(lo=left, hi=right, center=float(m.c[0]), error=float(m.e),
                                   coefficients=[float(v) for v in m.c[1:]], lower=lower))
                continue
        except SplitRequired:
            pass
        if depth == max_depth:
            return dict(positive=False, covered_leaves=len(leaves), failed=[left, right])
        mid = (left + right) / 2
        stack.extend([(mid, right, depth + 1), (left, mid, depth + 1)])
    return dict(positive=True, leaves=leaves, minimum=min(item["lower"] for item in leaves))


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "right"
    history = json.loads(args.previous.read_text())["rows"]
    reference = {(r["id"], r["group"], r["scale"]): r for r in history if r["layer"] == 16}
    samples = [r for r in anchor_items(tok, (args.benign, args.harmful)) if (r[1], r[0], 1.) in reference]
    assert len(samples) == 12
    trace = np.load(args.trace, allow_pickle=False)
    lookup = {key: i for i, key in enumerate(trace["anchor_test.keys"])}
    heads = torch.from_numpy(trace["anchor_pair_readout"][[lookup[r[1]] for r in samples]])
    directions = heads[:, 0] - heads[:, 1]
    adapter = np.load(args.adapters, allow_pickle=False)
    a, b = [torch.from_numpy(adapter[f"template.171.{k}"]) for k in ("a", "b")]
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").eval().model
    layer = model.layers[-2:]
    assert len(model.layers) == 18 and not layer[1].self_attn.is_sliding
    ids = tok.pad({"input_ids": [r[3] for r in samples]}, return_tensors="pt")
    lengths = ids.attention_mask.sum(1)
    cache = {}
    def record(module, xs, y):
        cache["h"], cache["base"] = xs[0], y
    handles = [layer[0].mlp.down_proj.register_forward_hook(record),
               layer[0].pre_feedforward_layernorm.register_forward_pre_hook(
                   lambda _, xs: cache.update(residual=xs[0]))]
    try:
        original = model(**ids, use_cache=False).last_hidden_state
    finally:
        for hook in handles:
            hook.remove()
    positions = torch.arange(ids.input_ids.shape[-1])[None, :]
    cos, sin = model.rotary_emb(original, positions)
    update = cache["h"].double() @ a.double().T @ b.double().T
    final_gain = 1 + model.norm.weight.double()
    print("Captured one-block inputs", round(time.monotonic()-start, 2), flush=True)
    # Use the library block itself as an independent implementation at five scales.
    empirical = {}
    for scale in (0., .125, .5, .75, 1.):
        x = cache["residual"] + layer[0].post_feedforward_layernorm(cache["base"] + scale * update.float())
        length = x.shape[1]
        mask = torch.full((length, length), float("-inf")).triu(1)[None, None]
        outputs = layer[1](x, attention_mask=mask, position_embeddings_global=(cos, sin),
                           position_embeddings_local=(cos, sin))[0]
        last = outputs[torch.arange(len(x)), lengths-1]
        margin = (model.norm(last) * directions).sum(-1)
        numer = (last.double() * final_gain * directions).sum(-1)
        empirical[scale] = (margin, numer)
    rows = []
    for i, sample in enumerate(samples):
        n = int(lengths[i])
        case = (cache["base"][i,:n].double(), cache["residual"][i,:n].double(), update[i,:n],
                cos[0,:n].double(), sin[0,:n].double(), directions[i].double())
        for scale in (.125, 1.):
            prior = reference[sample[1], sample[0], scale]
            initial = float(empirical[0.][0][i])
            moved = float(empirical[scale][0][i])
            mismatch = max(abs(initial-prior["initial_margin"]), abs(moved-prior["updated_margin"]))
            if mismatch > 0.002:
                raise ValueError(f"Unexpected difference from recorded logits {mismatch}")
            row = dict(id=sample[1], group=sample[0], scale=scale, initial=initial, moved=moved,
                       historical_difference=mismatch, scalar=prior["range_capped"]["positive"],
                       probes={str(t):float(v[1][i]) for t,v in empirical.items() if t <= scale})
            for name, degree, depth in (("linear",1,0), ("cubic",3,0), ("adaptive",3,args.depth)):
                t0 = time.monotonic()
                result = bound(case, layer, final_gain, scale, degree, depth)
                result["seconds"] = time.monotonic()-t0
                if result["positive"]:
                    for t, value in row["probes"].items():
                        for leaf in result["leaves"]:
                            if leaf["lo"] <= float(t) <= leaf["hi"] and value < leaf["lower"] - 1e-4:
                                raise AssertionError("Sampled readout below numerical enclosure")
                row[name] = result
            print(i, scale, [(k, row[k]["positive"],len(row[k].get("leaves",[]))) for k in ("linear","cubic","adaptive")],
                  round(time.monotonic()-start, 1), flush=True)
            rows.append(row)
    report = dict(scope="float64 Taylor models with captured float32 trace, final logit numerator",
                  trace=sha(args.trace), factors=sha(args.adapters), previous=sha(args.previous),
                  wall_seconds=time.monotonic()-start, max_depth=args.depth, rows=rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model","trace","adapters","benign","harmful","previous","output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--depth", type=int, default=6)
    run(parser.parse_args())
