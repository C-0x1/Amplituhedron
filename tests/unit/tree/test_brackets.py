import pytest
import sympy

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.exact_linalg import det, matmul
from amplituhedron.tree.brackets import all_brackets, bracket, bracket_symbolic, twisted_bracket, z_bracket
from amplituhedron.tree.external_data import moment_curve_data

Z = moment_curve_data([0, 1, 2, 3, 4], 4)
Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]


def test_antisymmetry_and_scaling():
    assert bracket(Y, Z, (2, 4)) == -bracket(Y, Z, (4, 2)) != 0
    assert bracket(Y, Z, (3, 3)) == 0
    G = [[2, 1], [5, 7]]
    for labels in [(1, 2), (2, 5), (3, 4)]:
        assert bracket(matmul(G, Y), Z, labels) == det(G) * bracket(Y, Z, labels)


def test_twisted_labels():
    assert twisted_bracket(Y, Z, (5, 6), 2) == -bracket(Y, Z, (5, 1))
    assert twisted_bracket(Y, Z, (5, 6)) == -bracket(Y, Z, (5, 1))
    assert twisted_bracket(Y, Z, (5, 6), 3) == bracket(Y, Z, (5, 1))
    assert twisted_bracket(Y, Z, (2, 3)) == bracket(Y, Z, (2, 3))
    assert twisted_bracket(Y, Z, (6, 7)) == bracket(Y, Z, (1, 2))
    with pytest.raises(ValidationError):
        twisted_bracket(Y, Z, (0, 1))


def test_data_brackets_and_tables():
    assert z_bracket(Z, (1, 2, 3, 4)) == 12 and z_bracket(Z, (2, 1, 3, 4)) == -12
    table = all_brackets(Y, Z)
    assert len(table) == 10 and all(table[I] == bracket(Y, Z, I) for I in table)
    assert all_brackets(Y, Z, 2) == table and len(all_brackets([], Z)) == 5
    with pytest.raises(DimensionError):
        all_brackets(Y, Z, 3)
    with pytest.raises(DimensionError):
        bracket(Y, Z, (1, 2, 3))
    with pytest.raises(ValidationError):
        bracket(Y, Z, (1, 6))


def test_symbolic():
    assert bracket_symbolic(Y, Z, (1, 2)) == bracket(Y, Z, (1, 2))
    y1, y2, y3 = sympy.symbols("y1 y2 y3")
    Z3 = moment_curve_data([0, 1, 2], 3)
    expr = bracket_symbolic([[y1, y2, y3]], Z3, (1, 2))
    assert sympy.expand(expr - (y3 - y2)) == 0
    assert expr.subs({y1: 2, y2: 3, y3: 7}) == bracket([[2, 3, 7]], Z3, (1, 2)) == 4
    assert bracket_symbolic([], sympy.Matrix(Z3), (1, 2, 3)) == 2
    with pytest.raises(DimensionError):
        bracket_symbolic([[y1, y2, y3]], Z3, (1,))
