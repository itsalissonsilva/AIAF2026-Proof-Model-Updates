from fractions import Fraction as F
from math import sqrt

import numpy as np

from certify_gemma import exact_grid, family_lower, numer_lower, rational_vector, sqrt_bounds, suffix_data, witness


def test_ieee_subnormal_round_trip_and_finite_rejection():
    x = np.array([0, 1.125, -2.75, np.nextafter(np.float32(0), np.float32(1))], dtype=np.float32)
    integer, scale = exact_grid(x)
    assert rational_vector(integer, scale) == [F(float(v)) for v in x]
    try:
        exact_grid(np.array([float("nan")]))
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite encodings must be rejected")


def test_roots_enclose_exact_values_and_preserve_perfect_squares():
    for x in (F(0), F(2), F(1, 7), F(9, 16)):
        lo, hi = sqrt_bounds(x)
        assert lo**2 <= x <= hi**2
        assert hi - lo <= 2**-60
        if x == F(9, 16):
            assert lo == hi == F(3, 4)


def test_scaled_witness_uses_correct_signed_endpoint():
    row = witness("negative-alpha", F(-2, 3), F(1), F(1, 2), F(3, 4))
    assert row["alpha"] < 0
    assert row["alpha"] * row["rootHi"] + row["betaLower"] > 0
    assert numer_lower(F(-2, 3), F(1), F(1, 2), F(3, 4)) == F(1, 2)


def test_directional_family_controls_reference_cancellation():
    q = F(401, 100)
    alpha, beta, eps, radius = F(-1), F(2), F(1, 100), F(1, 10)
    directions = []
    for mode in (False, True):
        inner, lo, hi = family_lower(F(4), F(1), beta, alpha, q, 1, eps, radius, mode)
        directions.append(numer_lower(alpha, inner, lo, hi))
    assert directions[1] > directions[0]
    for d in (F(-1, 10), F(0), F(1, 10)):
        measured = float(alpha) * sqrt(float(eps + (2+d)**2)) + float(beta+d)
        assert float(directions[1]) <= measured + 1e-14


def test_suffix_margin_range_covers_zero_branch_and_signed_score():
    result = suffix_data([F(3), F(-2)], [F(0), F(0)], [F(1), F(1)], [F(1), F(0)],
                         F(3), F(1, 100), F(1, 100))
    lo, hi = result[-2:]
    expected_sq = F(9) / (F(13, 2) + F(1, 100))
    assert 0 < lo <= hi
    assert lo**2 <= expected_sq <= hi**2
