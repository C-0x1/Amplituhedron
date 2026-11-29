from fractions import Fraction

import mpmath
import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.numerical.precision import (
    det_mp,
    digits_of_agreement,
    maximal_minors_mp,
    minor_errors,
    to_mp_matrix,
    working_precision,
)


def hilbert(size):
    return [[Fraction(1, i + j + 1) for j in range(size)] for i in range(size)]


def test_det_mp_matches_exact_hilbert_determinant():
    H = hilbert(8)
    exact = exact_det(H)
    approx = det_mp(H, digits=50)
    assert digits_of_agreement(approx, exact) >= 40


def test_float64_loses_digits_on_hilbert_determinant():
    # Measured: the float64 relative error of the 8 x 8 Hilbert determinant is about 2.5e-9,
    # which is enough to show the loss of digits against the 40-digit multi-precision value.
    H = hilbert(8)
    exact = float(exact_det(H))
    float_det = float(np.linalg.det(np.array([[float(x) for x in row] for row in H])))
    assert abs(float_det - exact) / abs(exact) > 1e-9


def test_working_precision_restores_and_validates():
    before = mpmath.mp.dps
    with working_precision(33) as digits:
        assert digits == 33 and mpmath.mp.dps == 33
    assert mpmath.mp.dps == before
    with pytest.raises(ValidationError), working_precision(0):
        pass


def test_to_mp_matrix_rounds_exact_entries_once():
    with working_precision(30):
        M = to_mp_matrix([[Fraction(1, 3), 2]])
        assert abs(M[0, 0] - mpmath.mpf(1) / 3) < mpmath.mpf(10) ** -29
        assert M[0, 1] == 2


def test_det_mp_rejects_non_square_and_handles_small_cases():
    with pytest.raises(ValidationError):
        det_mp([[1, 2, 3]])
    assert float(det_mp([[Fraction(1, 2), 0], [0, 4]], digits=30)) == pytest.approx(2.0)


def test_maximal_minors_and_errors_against_exact():
    C = [[1, 0, 1, 2], [0, 1, 1, 3]]
    minors = maximal_minors_mp(C, digits=50)
    assert set(minors) == {(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)}
    assert float(minors[(1, 2)]) == pytest.approx(1.0)
    errors = minor_errors(C, digits=50)
    assert max(errors.values()) < mpmath.mpf(10) ** -40
    with pytest.raises(ValidationError):
        maximal_minors_mp([[1, 2], [3, 4], [5, 6]])


def test_digits_of_agreement_values():
    assert digits_of_agreement(1.0, 1.0) == float("inf")
    assert round(digits_of_agreement(1.0, 1.000001), 3) == 6.0
    assert digits_of_agreement(0, 0) == float("inf")
    assert digits_of_agreement(0, 1) == 0.0
