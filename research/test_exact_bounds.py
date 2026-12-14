from fractions import Fraction as F

from exact_bounds import experiment, positive_semidefinite, spectral_sq_certificate, sqrt_up


def test_spectral_certificate_accepts_equality_and_rejects_too_small_limit():
    matrix = [[F(1), F(1)], [F(0), F(0)]]
    assert spectral_sq_certificate(matrix, F(2))
    assert not spectral_sq_certificate(matrix, F(19, 10))


def test_rank_deficient_psd_and_nonzero_off_diagonal_at_zero_pivot():
    assert positive_semidefinite([[F(0), F(0)], [F(0), F(2)]])
    assert not positive_semidefinite([[F(0), F(1)], [F(1), F(2)]])


def test_sqrt_rounds_up_tiny_and_non_square_values():
    for value in (F(0), F(1, 10**18), F(2), F(4)):
        root = sqrt_up(value)
        assert value <= root**2
        assert root == 0 or (root - F(1, 10**6))**2 < value


def test_exact_residual_examples_cover_observed_output_shift():
    rows = experiment(20261213, 2)
    assert len(rows) == 4
    assert {row["regime"] for row in rows} == {"low", "high"}
    for row in rows:
        assert min(row["bounds"].values()) >= row["observed_shift"]
