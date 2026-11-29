from fractions import Fraction

import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.forms.amplituhedron_full import canonical_function_full
from amplituhedron.forms.pushforward import (
    agrees_with_m2_cell,
    agrees_with_simplex,
    cell_function_at,
    image_at,
    pushforward_at,
)
from amplituhedron.positroids.bridges import bridge_matrix
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.m2_cells import kermit_affine, kermit_cells
from amplituhedron.tree.mapping import amplituhedron_map, chart_of


def test_interval():
    Z = [[1, 0], [1, 1]]
    value = pushforward_at(lambda a: [[1, a[0]]], [Fraction(1, 3)], Z)
    assert value == 1 / (Fraction(1, 4) * Fraction(3, 4)) and image_at(lambda a: [[1, a[0]]], [2], Z) == [
        [3, 2]
    ]


def test_simplex_cells():
    Z = moment_curve_data(range(6), 5)
    assert agrees_with_simplex(Z, (1, 2, 3, 4, 5), [2, Fraction(1, 3), 5, 7])
    assert agrees_with_simplex(Z, (1, 3, 4, 5, 6), [Fraction(2, 7), 3, 1, Fraction(9, 2)])
    assert agrees_with_simplex(moment_curve_data(range(5), 3), (2, 3, 5), [4, Fraction(1, 6)])


def test_kermit_cells():
    Z = moment_curve_data(range(1, 7), 4)
    xs, ys = [Fraction(2, 3), 5], [3, Fraction(1, 4)]
    assert all(agrees_with_m2_cell(Z, cell, xs, ys) for cell in kermit_cells(6, 2))
    Z7 = random_positive_data(7, 5, seed=1, method="moment")
    assert agrees_with_m2_cell(Z7, (2, 4, 6), [1, 2, Fraction(1, 2)], [3, Fraction(1, 5), 2])


def test_positroid_cells_in_bridge_coordinates():
    Z = random_positive_data(4, 4, seed=3, method="moment")
    alphas = [Fraction(1, 2), 3, Fraction(5, 3), 2]
    Y = chart_of(amplituhedron_map(bridge_matrix((3, 4, 5, 6), alphas), Z))
    assert abs(cell_function_at((3, 4, 5, 6), Z, alphas)) == abs(canonical_function_full(Y, Z, 2))
    Z6 = moment_curve_data(range(1, 7), 4)
    cell = kermit_affine((2, 4), 6)
    assert cell_function_at(cell, Z6, [1, 2, 3, 4]) != 0
    with pytest.raises(ValidationError):
        cell_function_at((3, 4, 5, 6, 7), moment_curve_data(range(1, 6), 4), [1] * 6)


def test_errors():
    Z = [[1, 0], [1, 1]]
    with pytest.raises(ValidationError):
        pushforward_at(lambda a: [[1, a[0] + a[1]]], [1, 2], Z)
    with pytest.raises(DegeneracyError):
        pushforward_at(lambda a: [[1, a[0] ** 2 - 2 * a[0]]], [1], Z)
    with pytest.raises(DegeneracyError):
        pushforward_at(lambda a: [[a[0], -a[0]]], [1], Z)
