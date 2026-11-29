from fractions import Fraction

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.subsets import k_subsets
from amplituhedron.numerical.conditioning import (
    condition_number,
    condition_number_mp,
    conditioning_report,
    is_ill_conditioned,
    minor_condition,
    worst_conditioned_minor,
)


def hilbert(size):
    return [[Fraction(1, i + j + 1) for j in range(size)] for i in range(size)]


def test_identity_has_condition_one():
    assert condition_number([[1, 0], [0, 1]]) == pytest.approx(1.0)


def test_hilbert_six_is_flagged_at_a_stated_threshold():
    # The spectral condition number of the 6 x 6 Hilbert matrix is about 1.5e7: flagged at 1e6,
    # not at the default threshold of 1e12 that targets double-precision loss.
    H6 = hilbert(6)
    assert is_ill_conditioned(H6, threshold=1e6)
    assert not is_ill_conditioned(H6)


def test_minor_condition_and_worst_minor():
    C = [[1, 0, 1], [0, 1, 1]]
    assert minor_condition(C, (1, 2)) == pytest.approx(1.0)
    subset, value = worst_conditioned_minor(C)
    assert subset in k_subsets(3, 2)
    assert value == max(minor_condition(C, s) for s in k_subsets(3, 2))
    with pytest.raises(ValidationError):
        minor_condition(C, (1, 1))
    with pytest.raises(ValidationError):
        minor_condition(C, (1, 4))


def test_conditioning_report_fields():
    report = conditioning_report([[1, 0, 1], [0, 1, 1]])
    assert report.status.value == "numeric"
    assert report.value["shape"] == (2, 3)
    assert report.value["ill_conditioned"] is False
    with pytest.raises(ValidationError):
        worst_conditioned_minor([[1, 2], [3, 4], [5, 6]])


def test_multiprecision_condition_number_agrees_with_floats_where_floats_are_reliable():
    for size in (2, 4, 6):
        assert condition_number_mp(hilbert(size)) == pytest.approx(condition_number(hilbert(size)), rel=1e-6)
    assert condition_number_mp([[2, 0], [0, 1]]) == pytest.approx(2.0)


def test_multiprecision_condition_number_is_correct_beyond_double_precision():
    # Reference values of the spectral condition number of Hilbert matrices: 1.6e13, 1.7e16, 1.5e19.
    assert condition_number_mp(hilbert(10)) == pytest.approx(1.6025e13, rel=1e-3)
    assert condition_number_mp(hilbert(12)) == pytest.approx(1.7e16, rel=3e-2)
    assert 1e19 < condition_number_mp(hilbert(14)) < 1e20
    assert condition_number_mp(hilbert(14)) > 30 * condition_number_mp(hilbert(13))


def test_multiprecision_condition_number_of_singular_and_empty_matrices():
    assert condition_number_mp([[1, 2], [2, 4]]) == float("inf")
    with pytest.raises(ValidationError):
        condition_number_mp([])
