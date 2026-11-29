r"""Canonical forms of the positive Grassmannian and of its cells.

The canonical form of :math:`\mathrm{Gr}_{>0}(k, n)` is the gauge-fixed measure divided by the
product of the :math:`n` cyclically consecutive maximal minors; in positive coordinates of a cell
(for example bridge coordinates) the canonical form of the cell is
:math:`\prod_i d\alpha_i / \alpha_i`.
"""

from __future__ import annotations

from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.forms.calculus import pullback, volume_form
from amplituhedron.forms.exterior import DifferentialForm
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.bridges import bridge_matrix_symbolic

__all__ = [
    "cell_dlog_form",
    "check_top_form_dlog",
    "cyclic_minor_product",
    "gauge_fixed_measure_symbolic",
    "top_form_function",
]


def _sym(C: Any) -> Any:
    if isinstance(C, sympy.MatrixBase):
        return C
    return sympy.Matrix([[sympy.sympify(x) for x in row] for row in C])


def cyclic_minor_product(C: Any) -> Any:
    r"""Product of the minors on columns :math:`(i, \dots, i + k - 1)`, :math:`i = 1, \dots, n`.

    Columns beyond ``n`` wrap around with the twisted sign :math:`(-1)^{k-1}`, so every factor is
    positive on the totally positive Grassmannian.  The result is a sympy expression.
    """
    M = _sym(C)
    k, n = M.shape
    out = sympy.Integer(1)
    for i in range(n):
        cols = [M[:, (i + t) % n] * ((-1) ** (k - 1) if i + t >= n else 1) for t in range(k)]
        out *= sympy.Matrix.hstack(*cols).det()
    return sympy.factor(out)


def top_form_function(C: Any) -> Any:
    """The canonical function ``1 / cyclic_minor_product(C)`` of the positive Grassmannian."""
    product = cyclic_minor_product(C)
    if product == 0:
        raise DegeneracyError("a cyclically consecutive minor vanishes")
    return 1 / product


def cell_dlog_form(f: Any) -> DifferentialForm:
    r"""The canonical form :math:`\prod_i d\alpha_i / \alpha_i` of a cell in bridge coordinates."""
    cell = as_affine(f)
    d = cell.dimension()
    alphas = tuple(sympy.Symbol(f"alpha_{i + 1}", positive=True) for i in range(d))
    return DifferentialForm(alphas, {tuple(range(d)): 1 / sympy.Mul(*alphas)}, d)


def gauge_fixed_measure_symbolic(k: int, n: int) -> DifferentialForm:
    """The canonical form of the top cell in the chart ``[Id | A]`` with symbols ``a_i_j``."""
    entries = [[sympy.Symbol(f"a_{i + 1}_{j + 1}") for j in range(n - k)] for i in range(k)]
    C = sympy.Matrix.hstack(sympy.eye(k), sympy.Matrix(entries))
    variables = tuple(x for row in entries for x in row)
    return volume_form(variables) * top_form_function(C)


def check_top_form_dlog(k: int, n: int) -> bool:
    """Verify symbolically that the gauge-fixed form pulls back to plus or minus the dlog form.

    The bridge matrix of the top cell is brought to the chart ``[Id | A]`` and the measure of
    :func:`gauge_fixed_measure_symbolic` is pulled back to bridge coordinates.  The computation
    is exact but grows quickly; it is meant for small cases such as ``(1, 3)`` and ``(2, 4)``.

    References
    ----------
    [ArkaniHamedEtAl2016], [Postnikov2006]
    """
    top = AffinePermutation.top_cell(k, n)
    C = bridge_matrix_symbolic(top)
    A = (C[:, :k].inv() * C[:, k:]).applyfunc(sympy.cancel)
    measure = gauge_fixed_measure_symbolic(k, n)
    target = cell_dlog_form(top)
    rules = {measure.variables[i * (n - k) + j]: A[i, j] for i in range(k) for j in range(n - k)}
    pulled = pullback(measure, target.variables, rules).simplify()
    return pulled.equals(target) or pulled.equals(-target)
