from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import DimensionError
from amplituhedron.forms.adjoint import (
    adjoint_degree,
    adjoint_polynomial,
    adjoint_value,
    denominator,
    denominator_value,
    edge_intersections,
    vanishes_on_residual_points,
)
from amplituhedron.forms.polytope import canonical_function
from amplituhedron.forms.simplex import chart_symbols
from amplituhedron.tree.external_data import moment_curve_data

QUAD = [[1, 0, 0], [1, 2, 0], [1, 2, 1], [1, 0, 3]]
PENTAGON = moment_curve_data(range(5), 3)


def test_triangle_has_a_constant_adjoint():
    triangle = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
    poly = adjoint_polynomial(triangle)
    assert adjoint_degree(triangle) == 0 and poly.as_expr() != 0 and edge_intersections(triangle) == []
    y1, y2 = chart_symbols(2)
    assert sympy.expand(denominator(triangle) - y1 * y2 * (1 - y1 - y2)) == 0


def test_quadrilateral():
    assert adjoint_degree(QUAD) == 1
    points = edge_intersections(QUAD)
    assert len(points) == 2 and vanishes_on_residual_points(QUAD)
    finite = [[p[1] / p[0], p[2] / p[0]] for p in points if p[0] != 0]
    assert finite == [[Fraction(3), Fraction(0)]]
    assert any(p[0] == 0 for p in points)


def test_pentagon_on_the_moment_curve():
    assert adjoint_degree(PENTAGON) == 2 and len(edge_intersections(PENTAGON)) == 5
    assert vanishes_on_residual_points(PENTAGON)
    assert adjoint_value((1, 3, 3), PENTAGON) != 0


@pytest.mark.parametrize(
    "Z,Y", [(PENTAGON, (15, 40, 130)), (QUAD, (4, 4, 3)), (moment_curve_data(range(6), 3), (6, 15, 55))]
)
def test_function_is_adjoint_over_denominator(Z, Y):
    assert canonical_function(Y, Z) == adjoint_value(Y, Z) / denominator_value(Y, Z)
    assert denominator_value(Y, Z) > 0 and adjoint_value(Y, Z) > 0


def test_errors():
    with pytest.raises(DimensionError):
        adjoint_polynomial([[1, 0], [1, 1]])
