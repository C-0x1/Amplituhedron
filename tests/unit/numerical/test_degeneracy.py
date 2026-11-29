import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.numerical.degeneracy import (
    degeneracy_report,
    is_degenerate,
    near_zero_minors_float,
    numerical_rank,
    rank_deficiency,
)


def test_rank_two_matrix_has_large_gap():
    info = numerical_rank([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert info["rank"] == 2
    assert info["gap"] > 1e10
    assert len(info["singular_values"]) == 3


def test_zero_matrix_has_rank_zero_and_no_gap():
    info = numerical_rank([[0, 0], [0, 0]])
    assert info["rank"] == 0 and info["gap"] is None
    with pytest.raises(ValidationError):
        numerical_rank([])


def test_rank_deficiency_counts_missing_rank():
    assert rank_deficiency([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 1
    assert rank_deficiency([[1, 0], [0, 1]]) == 0


def test_degeneracy_report_recommends_exact_mode_for_tiny_minor():
    report = degeneracy_report([[1, 0, 1], [1, 1e-14, 2]])
    assert report.value["recommendation"] == "use exact mode"
    assert any(subset == (2, 3) for subset, _ in report.value["near_zero_minors"])


def test_degeneracy_report_recommends_precision_for_ill_conditioned_block():
    report = degeneracy_report([[1, 1], [1, 1 + 1e-13]])
    assert report.value["recommendation"] == "increase precision"
    assert report.value["ill_conditioned"] is True


def test_healthy_matrix_is_ok_and_not_degenerate():
    assert degeneracy_report([[1, 0], [0, 1]]).value["recommendation"] == "ok"
    assert is_degenerate([[1, 0], [0, 1]]) is False
    assert is_degenerate([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) is True


def test_near_zero_minors_handles_zero_matrix_and_custom_tolerance():
    everything = near_zero_minors_float([[0, 0], [0, 0]])
    assert len(everything) == 1 and everything[0][1] == 0.0
    assert near_zero_minors_float([[1, 0, 1], [1, 1e-6, 2]], tol=1e-9) == []
