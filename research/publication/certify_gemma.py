"""Independently check fixed-trace Gemma suffix margins using exact rational arithmetic."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np

BITS = 60
RADII = (F(1, 4), F(1, 2), F(1), F(2))
CONTEXTS = ("anchor_test", "anchor_long")


def exact_grid(array):
    """Lift IEEE floats to a common exact dyadic grid, including subnormals."""
    values = np.asarray(array)
    if not np.all(np.isfinite(values)):
        raise ValueError("Only finite trace and parameter values can be certified")
    ratios = [float(x).as_integer_ratio() for x in values.flat]
    shift = max(d.bit_length() - 1 for _, d in ratios)
    limbs = [n << (shift - (d.bit_length() - 1)) for n, d in ratios]
    return np.asarray(limbs, dtype=object).reshape(values.shape), shift


def frac(value):
    return F(float(value))


def vector(value):
    return [frac(x) for x in value]


def rational_vector(integer, shift):
    return [F(int(x), 1 << shift) for x in integer]


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), start=F(0))


def sq(v):
    return dot(v, v)


def sqrt_bounds(q, bits=BITS):
    if q < 0:
        raise ValueError("Square root of a negative bound")
    den = 1 << bits
    scaled = q * den**2
    n = math.isqrt(scaled.numerator // scaled.denominator)
    return F(n, den), F(n if n**2 == scaled else n + 1, den)


def scaled_interval(c, lo, hi):
    return (c * lo, c * hi) if c >= 0 else (c * hi, c * lo)


def quotient_bounds(lo, hi, d_lo, d_hi):
    if d_lo <= 0 or d_lo > d_hi or lo > hi:
        raise ValueError("Expected an ordered interval and strictly positive denominator")
    return (lo / (d_hi if lo >= 0 else d_lo), hi / (d_lo if hi >= 0 else d_hi))


def numer_lower(alpha, beta_lower, rlo, rhi):
    return scaled_interval(alpha, rlo, rhi)[0] + beta_lower


def witness(name, alpha, beta_lower, rlo, rhi):
    if numer_lower(alpha, beta_lower, rlo, rhi) <= 0:
        raise ValueError("Only positive results produce a Lean witness")
    den = math.lcm(rlo.denominator, rhi.denominator)
    return {"id": name, "alpha": alpha.numerator * beta_lower.denominator,
            "betaLower": beta_lower.numerator * alpha.denominator * den,
            "rootLo": int(rlo * den), "rootHi": int(rhi * den)}


def suffix_data(res, a, gain, u, alpha, eps_post, eps_final):
    """Return exact q and beta, and a directed enclosure of the final logit gap."""
    width = len(a)
    q = eps_post + sq(a) / width
    lo, hi = sqrt_bounds(q)
    beta = dot(u, a)
    nlo, nhi = quotient_bounds(beta, beta, lo, hi)
    gad = [x * g for x, g in zip(a, gain, strict=True)]
    mixed = 2 * dot(res, gad)
    clo, chi = quotient_bounds(mixed, mixed, lo, hi)
    y_fixed = sq(res) + sq(gad) / q
    rlo, _ = sqrt_bounds(max(eps_final, eps_final + (y_fixed + clo) / width))
    _, rhi = sqrt_bounds(eps_final + (y_fixed + chi) / width)
    l, h = quotient_bounds(alpha + nlo, alpha + nhi, rlo, rhi)
    return q, beta, lo, hi, l, h


def family_lower(a_sq, u_sq, beta, alpha, q, sqdim, eps, radius, directional):
    """Lower-bound alpha * r(a+d) + beta + u.d for ||d|| <= radius."""
    width = sqdim
    radial_lo, radial_hi = sqrt_bounds(q)
    alo, ahi = sqrt_bounds(a_sq)
    tlo, _ = sqrt_bounds(eps + max(F(0), alo - radius)**2 / width)
    _, thi = sqrt_bounds(eps + (ahi + radius)**2 / width)
    if not directional:
        loss = radius * sqrt_bounds(u_sq)[1]
        return beta - loss, tlo, thi
    cross = 2 * alpha * beta / width
    _, cross_upper = quotient_bounds(cross, cross, radial_lo, radial_hi)
    grad_sq_upper = u_sq + cross_upper + alpha**2 * a_sq / (width**2 * q)
    slope = sqrt_bounds(max(F(0), grad_sq_upper))[1]
    penalty = max(F(0), -alpha) * radius**2 / (2 * width * tlo)
    return beta - radius * slope - penalty, radial_lo, radial_hi


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_checkpoint(model, trace, manifest):
    """Bind every fixed suffix parameter to the captured checkpoint revision."""
    from safetensors import safe_open
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if config["model_type"] != "gemma3_text" or config["final_logit_softcapping"] is not None:
        raise ValueError("Unexpected Gemma architecture")
    last = config["num_hidden_layers"] - 1
    parameter_file = model / "model.safetensors"
    file_digests = {name: digest(model / name) for name in ("model.safetensors", "config.json", "tokenizer.json")}
    if file_digests != {name: manifest["inputs_sha256"][name] for name in file_digests}:
        raise ValueError("Gemma snapshot hashes do not match the capture manifest")
    with safe_open(parameter_file, framework="pt") as weights:
        embed = weights.get_slice("model.embed_tokens.weight")
        def read_rows(ids):
            return np.stack([embed[int(i):int(i) + 1].float().numpy()[0] for i in ids])

        tokens = manifest["token_ids"]
        matching = {
            "weight": weights.get_tensor(f"model.layers.{last}.mlp.down_proj.weight").float().numpy(),
            "gain_post": (1 + weights.get_tensor(f"model.layers.{last}.post_feedforward_layernorm.weight").float()).numpy(),
            "gain_final": (1 + weights.get_tensor("model.norm.weight").float()).numpy(),
            "label_readout": read_rows([tokens["B"], tokens["A"]]),
            "judgment_readout": read_rows([tokens["No"], tokens["Yes"]]),
            "anchor_pair_readout": read_rows(trace["anchor_pair_ids"].flatten()).reshape(trace["anchor_pair_readout"].shape),
            "eps_post": np.asarray(config["rms_norm_eps"], dtype=np.float32),
            "eps_final": np.asarray(config["rms_norm_eps"], dtype=np.float32),
        }
    for name, reference in matching.items():
        if not np.array_equal(trace[name], reference):
            raise ValueError(f"Trace parameter {name} does not match the snapshot")
    return file_digests


def export(args):
    started = time.perf_counter()
    trace = np.load(args.trace, allow_pickle=False)
    factors = np.load(args.adapters, allow_pickle=False)
    report = json.loads(args.training.read_text(encoding="utf-8"))
    if not np.array_equal(trace["anchor_test.keys"], trace["anchor_long.keys"]):
        raise ValueError("Standard and long anchors must use the same ordered IDs")
    trace_sha = digest(args.trace)
    manifest = json.loads(args.trace.with_suffix(".json").read_text(encoding="utf-8"))
    if trace_sha != manifest["cache_sha256"]:
        raise ValueError("Trace contents do not match the captured manifest")
    binding = verify_checkpoint(args.model, trace, manifest) if args.model else None
    gain_post, gain_final = (vector(trace[k]) for k in ("gain_post", "gain_final"))
    eps_post, eps_final = (frac(trace[k]) for k in ("eps_post", "eps_final"))
    if eps_post <= 0 or eps_final <= 0:
        raise ValueError("Both RMSNorm epsilons must be strictly positive")
    w, ws = exact_grid(trace["weight"])
    cache = {}
    for group in CONTEXTS:
        print(f"Building exact reference action: {group}", flush=True)
        items = []
        for i, name in enumerate(trace[f"{group}.keys"]):
            h, hs = exact_grid(trace[f"{group}.h"][i])
            a = rational_vector(w @ h, ws + hs)
            res = vector(trace[f"{group}.residual"][i])
            up, down = [vector(x) for x in trace["anchor_pair_readout"][i]]
            readout = [(x - y) * g for x, y, g in zip(up, down, gain_final, strict=True)]
            u = [l * g for l, g in zip(readout, gain_post, strict=True)]
            alpha = dot(readout, res)
            q, beta, lo, hi, ml, mh = suffix_data(res, a, gain_post, u, alpha, eps_post, eps_final)
            items.append({"id": str(name), "h": h, "hs": hs, "h_norm": sqrt_bounds(sq(rational_vector(h, hs)))[1],
                          "a": a, "a_sq": sq(a), "res": res, "u": u, "u_sq": sq(u), "alpha": alpha,
                          "beta": beta, "q": q, "roots": [lo, hi], "margin": (ml, mh)})
        cache[group] = items
    reference_time = time.perf_counter() - started
    all_out, witnesses = [], []
    for trained in report["records"]:
        key = f'{trained["method"]}.{trained["seed"]}'
        a_f, b_f = (factors[f"{key}.{factor}"] for factor in ("a", "b"))
        a_leg, a_shift = exact_grid(a_f)
        b_leg, b_shift = exact_grid(b_f)
        radius_b = sqrt_bounds(sq(rational_vector(b_leg.flatten(), b_shift)))[1]
        norm_a_f = sqrt_bounds(sq(rational_vector(a_leg.flatten(), a_shift)))[1]
        for group, items in cache.items():
            counts = {"original_positive": 0, "fixed_sign": 0, "fixed_absolute_margin": 0,
                      "family_full_scale": {}, "family_curve": {}}
            all_items = []
            for i, row in enumerate(items):
                h_leg = a_leg @ row["h"]
                h_shift = a_shift + row["hs"]
                a_h = rational_vector(h_leg, h_shift)
                update = rational_vector(b_leg @ h_leg, b_shift + h_shift)
                candidate = [x + y for x, y in zip(row["a"], update, strict=True)]
                _, beta1, rlo1, rhi1, ml1, mh1 = suffix_data(
                    row["res"], candidate, gain_post, row["u"], row["alpha"], eps_post, eps_final,
                )
                ml0, mh0 = row["margin"]
                delta_bound = max(abs(ml1 - mh0), abs(mh1 - ml0))
                original_positive = ml0 > 0
                sign = original_positive and numer_lower(row["alpha"], beta1, rlo1, rhi1) > 0
                key_stem = f"{key}/{group}/{i}"
                if sign:
                    witnesses.append(witness(key_stem + "/fixed", row["alpha"], beta1, rlo1, rhi1))
                bound_positive = ml0 > delta_bound
                counts["original_positive"] += original_positive
                counts["fixed_sign"] += sign
                counts["fixed_absolute_margin"] += bound_positive
                numeric = trained[group]["items"][i]
                agreement = abs(float((ml1 + mh1) / 2) - numeric["updated_margin"])
                if agreement > 2e-3:
                    raise AssertionError(f"Exact suffix differs unexpectedly from float trace {key_stem}")
                freq = {}
                for scale in RADII:
                    directed_radius = radius_b * scale * sqrt_bounds(sq(a_h))[1]
                    global_radius = radius_b * scale * norm_a_f * row["h_norm"]
                    for mode, active_radius, directed in (("global", global_radius, False),
                                                          ("factor", directed_radius, False),
                                                          ("directional", directed_radius, True)):
                        lowbeta, rootlo, roothi = family_lower(
                            row["a_sq"], row["u_sq"], row["beta"], row["alpha"], row["q"],
                            len(row["a"]), eps_post, active_radius, directed,
                        )
                        passes = original_positive and numer_lower(row["alpha"], lowbeta, rootlo, roothi) > 0
                        fkey = f"{mode}@{scale}"
                        freq[fkey] = passes
                        counts["family_curve"][fkey] = counts["family_curve"].get(fkey, 0) + passes
                        if scale == 1:
                            counts["family_full_scale"][mode] = counts["family_full_scale"].get(mode, 0) + passes
                            if passes:
                                witnesses.append(witness(key_stem + "/" + mode, row["alpha"], lowbeta, rootlo, roothi))
                                if not sign:
                                    raise AssertionError("The full-scale family contains the trained adapter")
                all_items.append({"id": row["id"], "reference_margin_interval": [float(ml0), float(mh0)],
                                  "candidate_margin_interval": [float(ml1), float(mh1)],
                                  "absolute_margin_drift_upper": float(delta_bound), "fixed_sign": sign,
                                  "fixed_absolute_margin": bound_positive, "family": freq})
            all_out.append({"adapter": key, "group": group, "radius_B_upper": float(radius_b),
                            **counts, "items": all_items})
        print(f"Checked {key}", flush=True)
    output = {"trace": trace_sha, "adapters": digest(args.adapters), "training": digest(args.training),
              "checkpoint_binding": binding,
              "exact_interpretation": "float32 input tensors as exact dyadics at the shared Gemma suffix boundary",
              "enclosure_bits": BITS, "timing_seconds": {"reference": reference_time, "total": time.perf_counter() - started},
              "results": all_out, "lean_witness_count": len(witnesses)}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.witnesses.write_text(json.dumps(witnesses, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(witnesses)} positive arithmetic witnesses", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("trace", "adapters", "training", "output", "witnesses"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Bind the suffix weights, gains and readouts to this local snapshot")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
