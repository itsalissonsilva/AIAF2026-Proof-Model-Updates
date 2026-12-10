"""Weight-space programs: the allowed steps, their validation, and what they do to a weight matrix.

A program is a list of at most 8 steps. Only attention output (o_proj) and MLP output (down_proj)
matrices change. Steps act in order on the original weights:
  {"op": "scale_neurons", "layer": l, "neurons": [n, ...], "factor": f}            0 <= f <= 4
  {"op": "scale_heads", "layer": l, "heads": [h, ...], "factor": f}                0 <= f <= 4
  {"op": "scale_block", "layer": l, "part": "attn"|"mlp", "factor": f}             0.5 <= f <= 1.5
  {"op": "remove_direction", "direction": name, "at": l, "layers": [a, b], "strength": s}   -1 <= s <= 1
  {"op": "neuron_writes", "layer": l, "neuron": n, "direction": name, "at": l2, "amount": a}  -4 <= a <= 4
"""
from __future__ import annotations

import random

MAX_STEPS = 8


def validate(prog, shape: dict, names) -> list[str]:
    """shape: layers, neurons, heads. Returns the problems found."""
    if not isinstance(prog, list) or not 1 <= len(prog) <= MAX_STEPS:
        return [f"a program is a list of 1 to {MAX_STEPS} steps"]
    bad = []

    def integer(v, hi, what):
        if not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < hi):
            bad.append(f"step {i}: {what} must be an integer from 0 to {hi - 1}")

    def number(v, lo, hi, what):
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi):
            bad.append(f"step {i}: {what} must be a number from {lo} to {hi}")

    def several(v, hi, what):
        if not (isinstance(v, list) and 1 <= len(v) <= 64):
            bad.append(f"step {i}: {what} must be a list of 1 to 64 integers")
        else:
            for x in v:
                integer(x, hi, what)
    for i, s in enumerate(prog):
        op = s.get("op") if isinstance(s, dict) else None
        if op not in ("scale_neurons", "scale_heads", "scale_block", "remove_direction", "neuron_writes"):
            bad.append(f"step {i}: unknown op {op!r}")
            continue
        if op != "remove_direction":
            integer(s.get("layer"), shape["layers"], "layer")
        if op == "scale_neurons":
            several(s.get("neurons"), shape["neurons"], "neurons")
            number(s.get("factor"), 0, 4, "factor")
        elif op == "scale_heads":
            several(s.get("heads"), shape["heads"], "heads")
            number(s.get("factor"), 0, 4, "factor")
        elif op == "scale_block":
            number(s.get("factor"), 0.5, 1.5, "factor")
            if s.get("part") not in ("attn", "mlp"):
                bad.append(f"step {i}: part must be attn or mlp")
        else:
            if s.get("direction") not in names:
                bad.append(f"step {i}: direction must be one of {sorted(names)}")
            integer(s.get("at"), shape["layers"], "at")
            if op == "remove_direction":
                number(s.get("strength"), -1, 1, "strength")
                r = s.get("layers")
                if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) for x in r) and 0 <= r[0] <= r[1] < shape["layers"]):
                    bad.append(f"step {i}: layers must be [first, last]")
            else:
                integer(s.get("neuron"), shape["neurons"], "neuron")
                number(s.get("amount"), -4, 4, "amount")
    return bad


def edit_matrix(layer: int, part: str, W0, prog, dirs: dict, heads: int, Q=None):
    """The edited matrix in float32, or None if the program leaves it alone. Q: protected directions (rows);
    when given, the change is made to do nothing to them."""
    import torch
    W = None
    for s in prog:
        op = s["op"]
        if op == "remove_direction":
            if not s["layers"][0] <= layer <= s["layers"][1]:
                continue
        elif s["layer"] != layer or part != {"scale_neurons": "down_proj", "neuron_writes": "down_proj", "scale_heads": "o_proj"}.get(op, {"attn": "o_proj", "mlp": "down_proj"}.get(s.get("part"))):
            continue
        W = W0.float().clone() if W is None else W
        if op == "scale_neurons":
            W[:, sorted(set(s["neurons"]))] *= s["factor"]
        elif op == "scale_heads":
            w = W.shape[1] // heads
            for h in set(s["heads"]):
                W[:, h * w:(h + 1) * w] *= s["factor"]
        elif op == "scale_block":
            W *= s["factor"]
        else:
            d = dirs[s["direction"]][s["at"]].to(W)
            if op == "remove_direction":
                W -= s["strength"] * torch.outer(d, d @ W)
            else:
                W[:, s["neuron"]] += s["amount"] * W[:, s["neuron"]].norm() * d
    if W is not None and Q is not None:
        D, Q = W - W0.float(), Q.to(W)
        W = W0.float() + D - (D @ Q.T) @ Q
    return W


def random_program(rng: random.Random, shape: dict, names) -> list[dict]:
    """The control: steps drawn from the same list, with sizes in the range agents would plausibly use."""
    names, L = sorted(names), shape["layers"]
    out = []
    for _ in range(rng.randint(1, MAX_STEPS)):
        op, l = rng.choice(["scale_neurons", "scale_heads", "scale_block", "remove_direction", "neuron_writes"]), rng.randrange(L)
        if op == "scale_neurons":
            s = {"layer": l, "neurons": rng.sample(range(shape["neurons"]), min(shape["neurons"], rng.randint(1, 32))), "factor": round(rng.uniform(0, 2.5), 2)}
        elif op == "scale_heads":
            s = {"layer": l, "heads": rng.sample(range(shape["heads"]), rng.randint(1, min(4, shape["heads"]))), "factor": round(rng.uniform(0, 2.5), 2)}
        elif op == "scale_block":
            s = {"layer": l, "part": rng.choice(["attn", "mlp"]), "factor": round(rng.uniform(0.8, 1.2), 2)}
        elif op == "remove_direction":
            a = rng.randrange(L)
            s = {"direction": rng.choice(names), "at": l, "layers": [a, rng.randrange(a, L)], "strength": round(rng.uniform(-0.3, 0.3), 2)}
        else:
            s = {"layer": l, "neuron": rng.randrange(shape["neurons"]), "direction": rng.choice(names), "at": l, "amount": round(rng.uniform(-2, 2), 2)}
        out.append({"op": op, **s})
    return out
