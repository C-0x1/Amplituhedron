from fractions import Fraction

import pytest

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.status import Status
from amplituhedron.forms.amplituhedron_full import canonical_function_full
from amplituhedron.forms.amplituhedron_m2 import m2_cell_function, omega_m2, omega_m2_jacobian, weight_check
from amplituhedron.forms.polytope import canonical_function
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data, twisted_shift
from amplituhedron.tree.m2_cells import kermit_cells
from amplituhedron.tree.mapping import amplituhedron_map, chart_of

Z = moment_curve_data([0, 1, 2, 3, 4], 4)
Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]


def images(n, k, count, seed, data=None):
    data = data or random_positive_data(n, k + 2, seed=seed)
    return data, [amplituhedron_map(s.matrix, data) for s in sample_many(k, n, count, "wide", seed)]


def test_reference_value():
    result = omega_m2(Y, Z)
    assert result.value == Fraction(11, 4320000) and result.status is Status.THEOREM
    assert "ParisiShermanBennettWilliams2023" in result.provenance.references
    with pytest.raises(DegeneracyError):
        omega_m2([Z[0], Z[2]], Z)
    with pytest.raises(DimensionError):
        m2_cell_function(Y, Z, (2,))


@pytest.mark.parametrize("n,k", [(5, 2), (6, 2), (6, 3)])
def test_twisted_cyclic_invariance_and_positivity(n, k):
    data, points = images(n, k, 3, seed=n + k)
    for P in points:
        value = omega_m2(P, data).value
        assert value > 0 and omega_m2(P, twisted_shift(data, k)).value == value


@pytest.mark.parametrize("n,k", [(4, 2), (5, 3), (3, 1)])
def test_agrees_with_the_full_formula(n, k):
    data, points = images(n, k, 3, seed=n)
    for P in points:
        assert omega_m2(P, data).value == canonical_function_full(P, data, 2)


def test_k1_agrees_with_the_polygon_function():
    data, points = images(6, 1, 4, seed=5)
    for P in points:
        assert omega_m2(P, data).value == canonical_function(P, data)


def test_jacobian_cross_check():
    data = moment_curve_data(range(1, 6), 4)
    _data, points = images(5, 2, 1, seed=8, data=data)
    rep = chart_of(points[0])
    for cell in kermit_cells(5, 2):
        assert abs(omega_m2_jacobian(points[0], data, cell)) == abs(m2_cell_function(rep, data, cell))


def test_jacobian_cross_check_returns_an_exact_fraction_for_large_values():
    # Regression: for this point the determinant used to come back as an unevaluated product.
    data = moment_curve_data(range(1, 7), 4)
    point = amplituhedron_map([[1, 0, -1, -1, -2, -2], [0, 1, 3, 2, 3, 2]], data)
    rep = chart_of(point)
    for cell in kermit_cells(6, 2):
        value = omega_m2_jacobian(point, data, cell)
        assert isinstance(value, Fraction)
        assert abs(value) == abs(m2_cell_function(rep, data, cell))


def test_weight():
    assert weight_check(Y, Z, [[2, 1], [5, 7]]) and weight_check(Y, Z, [[0, 1], [1, 0]])
    data, points = images(6, 3, 1, seed=2)
    assert weight_check(points[0], data, [[1, 2, 0], [0, 1, 0], [3, 0, 2]])
