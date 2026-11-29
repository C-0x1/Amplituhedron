r"""Pushforwards of dlog forms through the amplituhedron map (experimental).

For a cell with positive coordinates :math:`\alpha_1, \dots, \alpha_{km}` that is mapped
injectively to the amplituhedron, the canonical form of its image is the pushforward of
:math:`\prod_i d\alpha_i / \alpha_i`.  In chart coordinates :math:`Y = [\mathrm{Id} \mid y]` its
coefficient at the image point is

.. math:: \frac{1}{\prod_i \alpha_i \; \det\left( \partial y / \partial \alpha \right)} .

Everything in this module carries the label *experimental*: the formula is only the
contribution of the given preimage, so it is the full answer only where the map has degree one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det, inverse, matmul
from amplituhedron.core.types import ExactMatrix, to_exact, to_fraction
from amplituhedron.forms.amplituhedron_m2 import m2_cell_function
from amplituhedron.forms.simplex import simplex_function
from amplituhedron.positroids.affine import as_affine
from amplituhedron.positroids.bridges import bridge_matrix_generic
from amplituhedron.tree.m2_cells import kermit_matrix
from amplituhedron.tree.mapping import chart_of

__all__ = ["agrees_with_m2_cell", "agrees_with_simplex", "cell_function_at", "image_at", "pushforward_at"]

Parameterisation = Callable[[Sequence[Any]], Any]


def _rational(x: Any, rules: dict[Any, Any]) -> Any:
    value = sympy.sympify(x).subs(rules)
    # nsimplify can rewrite a large rational as a product, so it is only a fallback
    return value if value.is_Rational else sympy.nsimplify(value)


def _exact(M: Any, rules: dict[Any, Any]) -> ExactMatrix:
    return [[to_fraction(_rational(x, rules)) for x in row] for row in M]


def _evaluate(param: Parameterisation, alpha_point: Sequence[Any]) -> tuple[ExactMatrix, list[ExactMatrix]]:
    """The matrix ``C`` at the point and its exact partial derivatives (experimental)."""
    values = [to_fraction(a) for a in alpha_point]
    symbols = [sympy.Symbol(f"alpha_{i + 1}") for i in range(len(values))]
    rules = {s: sympy.Rational(v.numerator, v.denominator) for s, v in zip(symbols, values)}
    raw = param(symbols)
    C = [list(row) for row in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    derivatives = [
        _exact([[sympy.diff(sympy.sympify(x), s) for x in row] for row in C], rules) for s in symbols
    ]
    return _exact(C, rules), derivatives


def image_at(param: Parameterisation, alpha_point: Sequence[Any], Z: Any) -> ExactMatrix:
    """The image point ``C(alpha) Z`` (experimental module; this evaluation itself is exact)."""
    return matmul(_evaluate(param, alpha_point)[0], Z)


def pushforward_at(param: Parameterisation, alpha_point: Sequence[Any], Z: Any) -> Fraction:
    """Coefficient of the pushed-forward dlog form at the image of ``alpha_point`` (experimental).

    ``param`` maps a list of coordinates to a ``k x n`` matrix with entries that sympy can
    differentiate.  The number of coordinates must be ``k m``.  The value is the contribution
    of this single preimage; signs depend on the order of the coordinates.

    Raises
    ------
    DegeneracyError
        If the image is outside the chart or the differential of the map is singular there.
    """
    B = to_exact(Z)
    C, derivatives = _evaluate(param, alpha_point)
    k, m = len(C), len(B[0]) - len(C)
    if len(derivatives) != k * m:
        raise ValidationError(f"expected {k * m} coordinates for k = {k}, m = {m}, got {len(derivatives)}")
    Y = matmul(C, B)
    left = [row[:k] for row in Y]
    if det(left) == 0:
        raise DegeneracyError("the image point is outside the chart [Id | y]")
    left_inverse = inverse(left)
    y = [row[k:] for row in matmul(left_inverse, Y)]
    jacobian = []
    for dC in derivatives:
        dY = matmul(dC, B)
        d_left, d_right = [row[:k] for row in dY], [row[k:] for row in dY]
        moved = matmul(d_left, y)
        dy = matmul(left_inverse, [[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(d_right, moved)])
        jacobian.append([x for row in dy for x in row])
    determinant = det(jacobian)
    product = Fraction(1)
    for a in alpha_point:
        product *= to_fraction(a)
    if determinant == 0 or product == 0:
        raise DegeneracyError("the differential of the map is singular at this point")
    return 1 / (product * determinant)


def cell_function_at(f: Any, Z: Any, alpha_point: Sequence[Any]) -> Fraction:
    """Pushforward of the dlog form of a positroid cell in bridge coordinates (experimental).

    The cell must have dimension ``k m``.
    """
    cell = as_affine(f)
    m = len(to_exact(Z)[0]) - cell.k
    if cell.dimension() != cell.k * m:
        raise ValidationError(f"the cell has dimension {cell.dimension()}, expected k m = {cell.k * m}")
    return pushforward_at(lambda alphas: bridge_matrix_generic(cell, alphas), alpha_point, Z)


def agrees_with_simplex(Z: Any, labels: Sequence[int], alpha_point: Sequence[Any]) -> bool:
    """Compare the pushforward of a ``k = 1`` simplex cell with the simplex function (experimental).

    The comparison is up to sign.
    """
    B = to_exact(Z)
    a = tuple(sorted(labels))

    def param(alphas: Sequence[Any]) -> list[list[Any]]:
        row: list[Any] = [0] * len(B)
        row[a[0] - 1] = 1
        for label, alpha in zip(a[1:], alphas):
            row[label - 1] = alpha
        return [row]

    Y = chart_of(image_at(param, alpha_point, B))
    return abs(pushforward_at(param, alpha_point, B)) == abs(simplex_function(Y, B, a))


def agrees_with_m2_cell(Z: Any, cell: Sequence[int], xs: Sequence[Any], ys: Sequence[Any]) -> bool:
    """Compare the pushforward of a kermit cell with its closed formula, up to sign (experimental)."""
    B = to_exact(Z)
    k = len(tuple(cell))

    def param(alphas: Sequence[Any]) -> ExactMatrix | list[list[Any]]:
        symbolic = sympy.Matrix(kermit_matrix(cell, len(B), [1] * k, [1] * k))
        for r, i in enumerate(cell):
            symbolic[r, i - 1] = alphas[r]
            symbolic[r, i] = alphas[k + r]
        return [list(row) for row in symbolic.tolist()]

    point = [*xs, *ys]
    Y = chart_of(image_at(param, point, B))
    return abs(pushforward_at(param, point, B)) == abs(m2_cell_function(Y, B, cell))
