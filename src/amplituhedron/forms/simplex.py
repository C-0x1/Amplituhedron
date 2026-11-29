r"""Canonical forms of intervals, orthants and simplices.

For a simplex with vertices :math:`Z_{a_0}, \dots, Z_{a_m}` (sorted labels) and a point
:math:`Y` of projective space, the canonical function is

.. math::

   [a_0 \dots a_m](Y) = \frac{\langle a_0 \dots a_m \rangle^m}
        {\prod_{j=0}^{m} (-1)^j \langle Y\, a_0 \dots \widehat{a_j} \dots a_m \rangle} .

Every factor of the denominator is positive inside the simplex.  In the chart
:math:`Y = (1, y_1, \dots, y_m)` the canonical form is this function times
:math:`dy_1 \wedge \dots \wedge dy_m`.  For :math:`m = 4` the function is the R-invariant.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError, DimensionError, ValidationError
from amplituhedron.core.types import ExactMatrix, to_exact
from amplituhedron.forms.exterior import DifferentialForm, sort_sign
from amplituhedron.tree.brackets import bracket, z_bracket

__all__ = [
    "as_row",
    "chart_symbols",
    "interval_form",
    "orthant_form",
    "simplex_form",
    "simplex_function",
    "simplex_function_symbolic",
    "standard_simplex_form",
]
__features__ = ("C3",)


def chart_symbols(m: int) -> tuple[Any, ...]:
    """The symbols ``y1, ..., ym`` of the chart ``Y = (1, y1, ..., ym)``."""
    return tuple(sympy.symbols(f"y1:{m + 1}"))


def as_row(Y: Any, size: int) -> ExactMatrix:
    """A single projective point given as a vector or a one-row matrix, as an exact 1-row matrix."""
    nested = isinstance(Y[0], (list, tuple)) or hasattr(Y[0], "shape")
    row = to_exact(Y if nested else [Y])
    if len(row) != 1 or len(row[0]) != size:
        raise DimensionError(f"Y must be a single vector with {size} entries")
    return row


def interval_form(x: Any, a: Any, b: Any) -> DifferentialForm:
    r"""The form :math:`(b - a)\, dx / ((x - a)(b - x))` with residue ``+1`` at ``a`` and ``-1`` at ``b``."""
    a_, b_ = sympy.sympify(a), sympy.sympify(b)
    return DifferentialForm((x,), {(0,): (b_ - a_) / ((x - a_) * (b_ - x))})


def orthant_form(variables: Sequence[Any]) -> DifferentialForm:
    r"""The form :math:`\prod_i dx_i / x_i` of the positive orthant."""
    vs = tuple(variables)
    return DifferentialForm(vs, {tuple(range(len(vs))): 1 / sympy.Mul(*vs)})


def standard_simplex_form(variables: Sequence[Any]) -> DifferentialForm:
    r"""The form :math:`dx_1 \cdots dx_m / (x_1 \cdots x_m (1 - \sum_i x_i))` of the standard simplex."""
    vs = tuple(variables)
    return DifferentialForm(vs, {tuple(range(len(vs))): 1 / (sympy.Mul(*vs) * (1 - sympy.Add(*vs)))})


def _sorted_labels(labels: Sequence[int], m: int) -> tuple[int, tuple[int, ...]]:
    sign, ordered = sort_sign(tuple(labels))
    if sign == 0 or len(ordered) != m + 1:
        raise ValidationError(f"a simplex needs {m + 1} distinct labels, got {tuple(labels)}")
    return sign, ordered


def simplex_function(Y: Any, Z: Any, labels: Sequence[int]) -> Fraction:
    """The canonical function of a simplex at ``Y`` (exact).

    Labels in another order are sorted and the value is multiplied by the sign of the sorting
    permutation, so the function is antisymmetric in its labels.

    Raises
    ------
    DegeneracyError
        If ``Y`` lies on the hyperplane of a facet of the simplex.

    Examples
    --------
    >>> simplex_function(("1", "1/5", "1/3"), [[1, 0, 0], [1, 1, 0], [1, 0, 1]], (1, 2, 3))
    Fraction(225, 7)
    """
    B = to_exact(Z)
    m = len(B[0]) - 1
    row = as_row(Y, m + 1)
    sign, a = _sorted_labels(labels, m)
    den = Fraction(1)
    for j in range(m + 1):
        den *= (-1) ** j * bracket(row, B, a[:j] + a[j + 1 :])
    if den == 0:
        raise DegeneracyError(f"Y lies on the hyperplane of a facet of the simplex {a}")
    return sign * z_bracket(B, a) ** m / den


def simplex_function_symbolic(Z: Any, labels: Sequence[int]) -> Any:
    """The canonical function on ``Y = (1, y1, ..., ym)`` as a sympy expression; ``Z`` may be symbolic."""
    rows = Z.tolist() if hasattr(Z, "tolist") else [list(r) for r in Z]
    ZZ = [[sympy.sympify(x) for x in r] for r in rows]
    m = len(ZZ[0]) - 1
    sign, a = _sorted_labels(labels, m)
    y = [sympy.Integer(1), *chart_symbols(m)]

    def det(rows_: list[list[Any]]) -> Any:
        return sympy.Matrix(rows_).det(method="berkowitz")

    den = sympy.Integer(1)
    for j in range(m + 1):
        den *= (-1) ** j * det([y] + [ZZ[i - 1] for i in a[:j] + a[j + 1 :]])
    return sign * det([ZZ[i - 1] for i in a]) ** m / sympy.factor(den)


def simplex_form(Z: Any, labels: Sequence[int]) -> DifferentialForm:
    """The canonical form of a simplex in the chart ``Y = (1, y1, ..., ym)``."""
    m = len(Z[0]) - 1 if not hasattr(Z, "cols") else Z.cols - 1
    ys = chart_symbols(m)
    return DifferentialForm(ys, {tuple(range(m)): simplex_function_symbolic(Z, labels)})
