r"""Adjoint polynomials of convex polygons.

For a convex polygon with vertices :math:`Z_i = (1, x_i, y_i)` in cyclic order the canonical
function is :math:`\mathrm{adj}(Y) / \prod_i \langle Y\, i\, i{+}1 \rangle`, where the adjoint is a
polynomial of degree :math:`n - 3`.  It is characterised, up to a constant, by vanishing at the
:math:`n(n-3)/2` intersection points of the lines of non-adjacent edges.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import DimensionError
from amplituhedron.core.types import ExactMatrix, to_exact
from amplituhedron.forms.polytope import canonical_function_symbolic
from amplituhedron.forms.simplex import as_row, chart_symbols
from amplituhedron.tree.brackets import bracket

__all__ = [
    "adjoint_degree",
    "adjoint_polynomial",
    "adjoint_value",
    "denominator",
    "denominator_value",
    "edge_intersections",
    "vanishes_on_residual_points",
]
__features__ = ("C3",)


def _polygon(Z: Any) -> ExactMatrix:
    B = to_exact(Z)
    if len(B[0]) != 3 or len(B) < 3:
        raise DimensionError("a polygon needs at least three rows of the form (1, x, y)")
    return B


def _edges(n: int) -> list[tuple[int, int]]:
    return [(i, i % n + 1) for i in range(1, n + 1)]


def denominator(Z: Any) -> Any:
    r"""The product of the edge brackets :math:`\langle Y\, i\, i{+}1 \rangle` on ``Y = (1, y1, y2)``."""
    B = _polygon(Z)
    y = [sympy.Integer(1), *chart_symbols(2)]
    out = sympy.Integer(1)
    for i, j in _edges(len(B)):
        rows = [y, [sympy.sympify(v) for v in B[i - 1]], [sympy.sympify(v) for v in B[j - 1]]]
        out *= sympy.Matrix(rows).det()
    return sympy.expand(out)


def denominator_value(Y: Any, Z: Any) -> Fraction:
    r"""The product of the brackets :math:`\langle Y\, i\, i{+}1 \rangle` at a homogeneous point (exact)."""
    B = _polygon(Z)
    row = as_row(Y, 3)
    out = Fraction(1)
    for i, j in _edges(len(B)):
        out *= bracket(row, B, (i, j))
    return out


def adjoint_polynomial(Z: Any) -> sympy.Poly:
    """The adjoint as a polynomial in ``(y1, y2)``.

    References
    ----------
    [Warren1996], [ArkaniHamedBaiLam2017]
    """
    y1, y2 = chart_symbols(2)
    numerator, rest = sympy.fraction(sympy.cancel(canonical_function_symbolic(Z) * denominator(Z)))
    return sympy.Poly(sympy.expand(numerator / rest), y1, y2)


def adjoint_degree(Z: Any) -> int:
    """Total degree of the adjoint (``n - 3`` for a convex ``n``-gon)."""
    return int(adjoint_polynomial(Z).total_degree())


def _cross(u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def edge_intersections(Z: Any) -> list[list[Fraction]]:
    """Homogeneous coordinates ``(w, x, y)`` of the intersections of the lines of non-adjacent edges.

    Points with ``w = 0`` are at infinity (parallel edges).
    """
    B = _polygon(Z)
    edges = _edges(len(B))
    points = []
    for a in range(len(edges)):
        for b in range(a + 1, len(edges)):
            if set(edges[a]) & set(edges[b]):
                continue
            line_a = _cross(B[edges[a][0] - 1], B[edges[a][1] - 1])
            line_b = _cross(B[edges[b][0] - 1], B[edges[b][1] - 1])
            points.append(_cross(line_a, line_b))
    return points


def adjoint_value(Y: Any, Z: Any) -> Fraction:
    """The homogeneous adjoint at ``Y = (w, x, y)``: ``w^(n-3) adj(x / w, y / w)``, exact."""
    B = _polygon(Z)
    poly = adjoint_polynomial(B)
    w, x, y = as_row(Y, 3)[0]
    degree = len(B) - 3
    total = Fraction(0)
    for (i, j), c in poly.terms():
        total += Fraction(int(c.p), int(c.q)) * x**i * y**j * w ** (degree - i - j)
    return total


def vanishes_on_residual_points(Z: Any) -> bool:
    """Check that the adjoint vanishes at all intersection points of non-adjacent edge lines."""
    return all(adjoint_value(point, Z) == 0 for point in edge_intersections(Z))
