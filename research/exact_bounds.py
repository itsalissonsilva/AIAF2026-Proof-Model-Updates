"""Exact rational perturbation bounds on small residual ReLU networks."""
import argparse
import json
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
from random import Random
from time import perf_counter
import tracemalloc

SCALE = 10**6


def sqrt_up(value):
    """Round a nonnegative rational square root upward on a fixed rational grid."""
    if value < 0:
        raise ValueError("Cannot take square root of negative value")
    scaled = value * SCALE**2
    root = isqrt(scaled.numerator // scaled.denominator)
    return F(root + (root**2 < scaled), SCALE)


def norm(v):
    return sqrt_up(sum(vi**2 for vi in v))


def frobenius_sq(matrix):
    return sum(x**2 for row in matrix for x in row)


def gram(matrix):
    columns = tuple(zip(*matrix))
    return [[sum(x * y for x, y in zip(left, right)) for right in columns] for left in columns]


def positive_semidefinite(matrix):
    """Exact Schur-complement test on a symmetric rational matrix."""
    remaining = [list(row) for row in matrix]
    while remaining:
        pivot = remaining[0][0]
        edge = remaining[0][1:]
        if pivot < 0 or (pivot == 0 and any(edge)):
            return False
        remaining = [
            [entry - edge[i] * edge[j] / pivot if pivot else entry for j, entry in enumerate(row[1:])]
            for i, row in enumerate(remaining[1:])
        ]
    return True


def spectral_sq_certificate(matrix, limit):
    """Check ||matrix||_2^2 <= limit via exact PSD of limit*I - A.T*A."""
    return limit >= 0 and positive_semidefinite(
        [[(limit if i == j else 0) - x for j, x in enumerate(row)] for i, row in enumerate(gram(matrix))]
    )


def spectral(matrix):
    low, high = F(0), frobenius_sq(matrix)
    for _ in range(12):
        middle = (low + high) / 2
        if spectral_sq_certificate(matrix, middle):
            high = middle
        else:
            low = middle
    if not spectral_sq_certificate(matrix, high):
        raise AssertionError("Displayed spectral upper limit failed exact verification")
    return sqrt_up(high)


def matvec(matrix, vector):
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def residual(matrix, x):
    return [xi + max(F(0), yi) for xi, yi in zip(x, matvec(matrix, x))]


def prepare(seed, batch):
    rng = Random(seed)
    for regime, leakage in (("low", F(1, 100)), ("high", F(1, 2))):
        for case in range(batch):
            x = [F(rng.randint(90, 110), 100), F(rng.randint(65, 90), 100),
                 leakage * F(rng.randint(-10, 10), 10), leakage * F(rng.randint(-10, 10), 10)]
            layers = []
            for _ in range(3):
                original = [[F(int(i == j), 4) for j in range(4)] for i in range(4)]
                change = [[F(rng.randint(-4, 4), 1000 if j < 2 else 100) for j in range(4)] for _ in range(4)]
                updated = [[a + b for a, b in zip(row, drift)] for row, drift in zip(original, change)]
                layers.append((original, updated, change))
            yield regime, case, x, layers


def experiment(seed, batch):
    examples = []
    for regime, case, x, layers in prepare(seed, batch):
        base, updated = x, x
        bounds = {kind: F(0) for kind in ("global_frobenius", "split_frobenius", "split_spectral")}
        global_radius = F(0)
        relative_pass = []
        for original, candidate, change in layers:
            on, off = [row[:2] for row in change], [row[2:] for row in change]
            original_on = [row[:2] for row in original]
            relative_pass.append(frobenius_sq(on) <= F("0.006")**2 * frobenius_sq(original_on))
            base_factor = 1 + spectral(candidate)
            p, q = norm(base[:2]), norm(base[2:])
            local = {
                "global_frobenius": sqrt_up(frobenius_sq(change)) * norm(base),
                "split_frobenius": sqrt_up(frobenius_sq(on)) * p + sqrt_up(frobenius_sq(off)) * q,
                "split_spectral": spectral(on) * p + spectral(off) * q,
            }
            bounds = {kind: base_factor * previous + local[kind] for kind, previous in bounds.items()}
            global_radius = base_factor * global_radius + spectral(change) * norm(base)
            base, updated = residual(original, base), residual(candidate, updated)
        m0, m1 = base[0] - base[1], updated[0] - updated[1]
        error = abs(m1 - m0)
        bounds["global_spectral"] = global_radius
        limits = {kind: sqrt_up(F(2)) * d for kind, d in bounds.items()}
        if any(error > ceiling for ceiling in limits.values()):
            raise AssertionError(f"Exact bound violation: {regime} case {case}")
        examples.append({
            "regime": regime, "case": case, "base_margin": float(m0), "updated_margin": float(m1),
            "observed_shift": float(error), "baseline_relative_pass_all_layers": all(relative_pass),
            "bounds": {kind: float(ceiling) for kind, ceiling in limits.items()},
            "certified_positive": {kind: m0 > ceiling for kind, ceiling in limits.items()},
        })
    return examples


def verification_cost(seed):
    """Compare numerical estimates and exact spectral verification on 24 fixed local products."""
    import numpy as np

    matrices = [
        [row[:2] for row in change]
        for _regime, _case, _input, layers in prepare(seed, 4)
        for _ref, _updated, change in layers
    ]
    arrays = [np.asarray(matrix, dtype=float) for matrix in matrices]

    def measure(function):
        started = perf_counter()
        result = function()
        seconds = perf_counter() - started
        tracemalloc.start()
        try:
            function()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return result, {"seconds": seconds, "peak_python_bytes": peak_bytes}

    _, numerical = measure(lambda: [np.linalg.norm(a, ord=2) for a in arrays])
    bounds, generation = measure(lambda: [spectral(a) for a in matrices])
    claims = json.dumps(
        [[c.numerator, c.denominator] for c in bounds], separators=(",", ":"),
    ).encode()

    def verify():
        radii = [F(n, d) for n, d in json.loads(claims)]
        return all(
            radius >= 0 and spectral_sq_certificate(matrix, radius**2)
            for matrix, radius in zip(matrices, radii, strict=True)
        )

    accepted, verification = measure(verify)
    if not accepted:
        raise AssertionError("Generated certificate did not verify")
    return {"matrices": len(matrices), "matrix_shape": [4, 2], "radius_payload_bytes": len(claims),
            "numerical_svd": numerical, "exact_generation": generation, "exact_verification": verification}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--cases-per-regime", type=int, default=64)
    args = parser.parse_args()
    if args.cases_per_regime < 1:
        parser.error("--cases-per-regime must be positive")
    start = perf_counter()
    rows = experiment(args.seed, args.cases_per_regime)
    benchmark = verification_cost(args.seed)
    result = {"seed": args.seed, "cases_per_regime": args.cases_per_regime,
              "elapsed_seconds": perf_counter() - start,
              "certificate_benchmark": benchmark,
              "summary": {
                  regime: {kind: sum(row["certified_positive"][kind] for row in rows if row["regime"] == regime)
                           for kind in rows[0]["certified_positive"]}
                  for regime in ("low", "high")
              }, "examples": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
