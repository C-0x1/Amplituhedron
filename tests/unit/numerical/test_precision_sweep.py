from fractions import Fraction

import mpmath
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.numerical.precision import det_mp
from amplituhedron.numerical.precision_sweep import (
    error_versus_digits,
    float_error_study,
    stability_curve,
    summarize_sweep,
)


def hilbert(size):
    return [[Fraction(1, i + j + 1) for j in range(size)] for i in range(size)]


def test_precision_sweep_error_decreases_with_digits_for_hilbert_determinant():
    H = hilbert(8)
    exact = exact_det(H)
    rows = error_versus_digits(lambda: exact, lambda d: det_mp(H, digits=d), [15, 25, 35, 45])
    errors = [row["rel_error"] for row in rows]
    assert all(later < earlier for earlier, later in zip(errors, errors[1:], strict=False))
    summary = summarize_sweep(rows)
    assert summary["decreasing"] is True
    assert summary["rows"] == 4
    assert summary["max_error"] == pytest.approx(errors[0])


def test_precision_sweep_needs_precisions():
    with pytest.raises(ValidationError):
        error_versus_digits(lambda: Fraction(1), lambda d: mpmath.mpf(1), [])


def test_float_error_study_on_well_conditioned_matrix():
    study = float_error_study([[1, 2, 0], [0, 1, 3]])
    assert study["max_relative_error"] < 1e-9
    assert len(study["minors"]) == 3
    with pytest.raises(ValidationError):
        float_error_study([[1], [2], [3]])


def test_stability_curve_tracks_smallest_minor():
    rows = stability_curve(lambda t: [[1, 1], [1, 1 + t]], [Fraction(1, 10), Fraction(1, 1000)])
    smallest = [row["smallest_minor"] for row in rows]
    assert smallest == [Fraction(1, 10), Fraction(1, 1000)]
    assert all(row["float_max_relative_error"] < 1e-9 for row in rows)


def test_summarize_sweep_detects_increasing_errors_and_rejects_empty():
    summary = summarize_sweep([{"digits": 10, "rel_error": 1e-15}, {"digits": 20, "rel_error": 1e-5}])
    assert summary["decreasing"] is False
    with pytest.raises(ValidationError):
        summarize_sweep([])
