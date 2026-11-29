from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError, DimensionError, ValidationError
from amplituhedron.forms.residues import residue
from amplituhedron.forms.simplex import (
    as_row,
    chart_symbols,
    interval_form,
    orthant_form,
    simplex_form,
    simplex_function,
    simplex_function_symbolic,
    standard_simplex_form,
)
from amplituhedron.tree.external_data import moment_curve_data

TRIANGLE = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]


def test_standard_triangle():
    value = simplex_function((1, Fraction(1, 5), Fraction(1, 3)), TRIANGLE, (1, 2, 3))
    assert (
        value
        == Fraction(225, 7)
        == 1 / (Fraction(1, 5) * Fraction(1, 3) * (1 - Fraction(1, 5) - Fraction(1, 3)))
    )
    assert simplex_form(TRIANGLE, (1, 2, 3)) == standard_simplex_form(chart_symbols(2))
    y1, y2 = chart_symbols(2)
    expr = simplex_function_symbolic(sympy.Matrix(TRIANGLE), (1, 2, 3))
    assert expr.subs({y1: sympy.Rational(1, 5), y2: sympy.Rational(1, 3)}) == sympy.Rational(225, 7)


def test_antisymmetry_and_weight():
    Z = moment_curve_data(range(6), 5)
    Y = [6, 15, 55, 225, 979]
    base = simplex_function(Y, Z, (1, 2, 3, 4, 5))
    assert base == Fraction(1, 1368576)
    assert simplex_function(Y, Z, (2, 1, 3, 4, 5)) == -base == simplex_function([Y], Z, (1, 2, 3, 5, 4))
    assert simplex_function([3 * v for v in Y], Z, (1, 2, 3, 4, 5)) == base / 3**5
    assert simplex_function_symbolic(TRIANGLE, (2, 1, 3)) == -simplex_function_symbolic(TRIANGLE, (1, 2, 3))


def test_positive_inside_and_poles():
    Z = moment_curve_data(range(4), 3)
    inside = [sum(col) for col in zip(Z[0], Z[1], Z[3])]
    assert simplex_function(inside, Z, (1, 2, 4)) > 0
    with pytest.raises(DegeneracyError):
        simplex_function(Z[0], Z, (1, 2, 4))
    with pytest.raises(ValidationError):
        simplex_function(inside, Z, (1, 2))
    with pytest.raises(ValidationError):
        simplex_function(inside, Z, (1, 2, 2))
    with pytest.raises(DimensionError):
        as_row([1, 2], 3)


def test_interval_and_orthant():
    x, y = sympy.symbols("x y")
    form = interval_form(x, 2, 5)
    assert residue(form, x, 2) == 1 and residue(form, x, 5) == -1
    assert simplex_form([[1, 2], [1, 5]], (1, 2)) == interval_form(chart_symbols(1)[0], 2, 5)
    assert orthant_form((x, y)).top_coefficient() == 1 / (x * y)
    assert residue(residue(orthant_form((x, y)), x), y) == 1
