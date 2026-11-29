from fractions import Fraction

import pytest

from amplituhedron.core.errors import PositivityError, ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.external_data import is_positive_data, moment_curve_data
from amplituhedron.tree.mapping import amplituhedron_map
from amplituhedron.tree.sensitivity import (
    bracket_gradient,
    condition_number_of_map,
    perturb_data,
    sensitivity_report,
)

Z = moment_curve_data([0, 1, 2, 3, 4], 4)
C2 = [[1, 0, -1, -2, -3], [0, 1, 2, 3, 4]]
Y = amplituhedron_map(C2, Z)


def test_gradient_with_fixed_y_is_linear_in_the_label_rows():
    grad = bracket_gradient(Y, Z, (2, 4))
    assert [i for i, row in enumerate(grad, start=1) if any(row)] == [2, 4]
    assert sum(g * z for g, z in zip(grad[1], Z[1])) == bracket(Y, Z, (2, 4))
    assert sum(g * z for g, z in zip(grad[3], Z[3])) == bracket(Y, Z, (2, 4))
    with pytest.raises(ValidationError):
        bracket_gradient(Y, Z, (2, 2))
    with pytest.raises(ValidationError):
        bracket_gradient(Y, Z, (1, 2, 3))


def test_total_gradient_matches_a_finite_difference():
    grad = bracket_gradient(Y, Z, (1, 2), C2)
    h = Fraction(1, 10**6)
    for i, j in [(0, 1), (2, 3), (4, 0)]:
        moved = [list(row) for row in Z]
        moved[i][j] += h
        quotient = (bracket(amplituhedron_map(C2, moved), moved, (1, 2)) - bracket(Y, Z, (1, 2))) / h
        assert abs(quotient - grad[i][j]) < Fraction(1, 100)


def test_perturbation():
    moved = perturb_data(Z, Fraction(1, 1000), seed=3)
    assert is_positive_data(moved) and moved != Z and moved == perturb_data(Z, Fraction(1, 1000), seed=3)
    assert perturb_data(Z, 0, seed=3) == Z
    with pytest.raises(PositivityError):
        perturb_data(Z, 50, seed=3)


def test_first_order_error_is_quadratic():
    coarse = sensitivity_report(C2, Z, 2, Fraction(1, 200)).value
    fine = sensitivity_report(C2, Z, 2, Fraction(1, 400)).value
    assert set(coarse["brackets"]) == {(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)}
    for labels, row in coarse["brackets"].items():
        ratio = row["error"] / fine["brackets"][labels]["error"]
        assert Fraction(7, 2) < ratio < Fraction(9, 2)
        assert row["exact"] == row["predicted"] + row["error"]
    assert coarse["inside_before"] and coarse["inside_after"]
    assert 0 < coarse["max_rel_error"] < Fraction(1, 100)
    assert sensitivity_report(C2, Z, 2, Fraction(1, 200)).status is Status.EXACT


def test_report_for_other_m_and_conditioning():
    Z6 = moment_curve_data(range(1, 7), 5)
    C = sample_positive(1, 6, seed=2).matrix
    m4 = sensitivity_report(C, Z6, 4, Fraction(1, 10**4)).value
    assert len(m4["brackets"]) == 9 and m4["inside_after"]
    C5 = sample_positive(2, 5, seed=1).matrix
    m1 = sensitivity_report(C5, moment_curve_data(range(1, 6), 3), 1, Fraction(1, 10**4))
    assert len(m1.value["brackets"]) == 5
    kappa = condition_number_of_map(C2, Z)
    assert kappa >= 1.0 and condition_number_of_map([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], Z) == float("inf")
    assert condition_number_of_map([[1, 0]], [[1, 0], [0, 1]]) == pytest.approx(1.0)
