import pytest

from amplituhedron.grassmannian.stability import (
    exact_vs_float,
    flip_probability,
    minor_gradient_bound,
    positivity_margin,
    safe_radius,
)
from amplituhedron.grassmannian.vandermonde import moment_matrix

C = moment_matrix([1, 2, 3, 4, 5], 2)


def test_radius_and_flips():
    r = safe_radius(C)
    assert r > 0
    assert flip_probability(C, r / 10, trials=200, seed=1) == 0.0
    assert flip_probability(C, 500.0, trials=200, seed=1) > 0.5
    assert minor_gradient_bound(C, (1, 2)) == 1 + 1 + 1 + 2
    assert minor_gradient_bound([[1, 2, 3]], (2,)) == 1.0


def test_margin_scale_invariant():
    scaled = [[7 * x for x in row] for row in C]
    assert positivity_margin(C) > 0
    assert positivity_margin(scaled) == pytest.approx(positivity_margin(C))


def test_exact_vs_float():
    report = exact_vs_float(moment_matrix([1, 2, 3, 4, 5, 6], 3))
    assert report["sign_disagreements"] == [] and report["max_rel_error"] < 1e-9
