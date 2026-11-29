r"""The canonical function of the :math:`m = 2` amplituhedron from the kermit triangulation.

For a kermit cell :math:`2 \le i_1 < \dots < i_k \le n - 1` put, with :math:`i = i_r`,

.. math::

   P_r = \langle Y\, i\, i{+}1 \rangle Z_1 + \langle Y\, i{+}1\, 1 \rangle Z_i
         + \langle Y\, 1\, i \rangle Z_{i+1} ,

the point of :math:`Y` in the plane of :math:`Z_1, Z_i, Z_{i+1}`.  Writing :math:`P = M Y`, the
canonical function of the cell is

.. math::

   \Omega_{\text{cell}}(Y) = \frac{\det(M)^2}
       {\prod_r \langle Y\, i_r\, i_r{+}1 \rangle \langle Y\, i_r{+}1\, 1 \rangle \langle Y\, 1\, i_r \rangle}

and the canonical function of the amplituhedron is the sum over all cells.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact
from amplituhedron.tree.brackets import bracket, bracket_symbolic
from amplituhedron.tree.m2_cells import kermit_cells
from amplituhedron.tree.mapping import chart_coordinates

__all__ = ["m2_cell_function", "omega_m2", "omega_m2_jacobian", "weight_check"]
__features__ = ("C3",)


def m2_cell_function(Y: Any, Z: Any, cell: Sequence[int]) -> Fraction:
    """Canonical function of one kermit cell at ``Y`` (exact).

    Raises
    ------
    DegeneracyError
        If one of the brackets in the denominator vanishes.
    """
    A, B = to_exact(Y), to_exact(Z)
    k = len(A)
    if len(B[0]) != k + 2 or len(tuple(cell)) != k:
        raise DimensionError("m = 2 needs k + 2 columns of Z and one index per row of Y")
    P, den = [], Fraction(1)
    for i in cell:
        a, b, c = bracket(A, B, (i, i + 1)), bracket(A, B, (i + 1, 1)), bracket(A, B, (1, i))
        P.append([a * z1 + b * zi + c * zj for z1, zi, zj in zip(B[0], B[i - 1], B[i])])
        den *= a * b * c
    if den == 0:
        raise DegeneracyError(f"Y lies on a pole of the kermit cell {tuple(cell)}")
    cols = next(c for c in combinations(range(k + 2), k) if det([[r[j] for j in c] for r in A]) != 0)
    det_m = det([[r[j] for j in cols] for r in P]) / det([[r[j] for j in cols] for r in A])
    return det_m**2 / den


def omega_m2(Y: Any, Z: Any) -> Result[Fraction]:
    """Canonical function of the ``m = 2`` amplituhedron at ``Y``: the sum over the kermit cells.

    References
    ----------
    [ArkaniHamedThomasTrnka2018], [ParisiShermanBennettWilliams2023]

    Examples
    --------
    >>> Z = [[1, t, t**2, t**3] for t in range(5)]
    >>> omega_m2([[-5, -20, -70, -254], [10, 30, 100, 354]], Z).value
    Fraction(11, 4320000)
    """
    A, B = to_exact(Y), to_exact(Z)
    total = sum((m2_cell_function(A, B, cell) for cell in kermit_cells(len(B), len(A))), Fraction(0))
    provenance = Provenance(
        Status.THEOREM,
        "sum over the kermit triangulation",
        assumptions=("Z has positive ordered maximal minors", "Y does not lie on a pole of a cell"),
        references=("ArkaniHamedThomasTrnka2018", "ParisiShermanBennettWilliams2023"),
    )
    return Result(total, provenance)


def omega_m2_jacobian(Y: Any, Z: Any, cell: Sequence[int]) -> Fraction:
    r"""Independent evaluation of a cell function as a Jacobian determinant.

    The form of the cell is :math:`\prod_r d\log x_r\, d\log y_r` in its positive coordinates.
    This function differentiates :math:`(\log x_r, \log y_r)` with respect to the chart
    coordinates of :math:`Y = [\mathrm{Id} \mid y]` symbolically and evaluates the determinant at
    the given point.  It agrees with :func:`m2_cell_function` at the representative
    :math:`[\mathrm{Id} \mid y]` up to sign.
    """
    A, B = to_exact(Y), to_exact(Z)
    k = len(A)
    point = chart_coordinates(A)
    symbols = [[sympy.Symbol(f"y_{r + 1}_{c + 1}") for c in range(2)] for r in range(k)]
    Ysym = [[sympy.Integer(int(r == c)) for c in range(k)] + symbols[r] for r in range(k)]
    logs = []
    for i in cell:
        a = bracket_symbolic(Ysym, B, (i, i + 1))
        logs.append(sympy.log(bracket_symbolic(Ysym, B, (i + 1, 1)) / a))
        logs.append(sympy.log(bracket_symbolic(Ysym, B, (1, i)) / a))
    flat = [s for row in symbols for s in row]
    numbers = [sympy.Rational(v.numerator, v.denominator) for row in point for v in row]
    values = dict(zip(flat, numbers))
    jacobian = sympy.Matrix([[sympy.diff(expr, s).subs(values) for s in flat] for expr in logs])
    value = sympy.Rational(jacobian.det())  # the entries are rational, so the determinant is exact
    return Fraction(int(value.p), int(value.q))


def weight_check(Y: Any, Z: Any, G: Any) -> bool:
    r"""Check the weight :math:`\Omega(G Y) = \det(G)^{-(k+2)}\, \Omega(Y)` exactly."""
    from amplituhedron.core.exact_linalg import matmul

    A, T = to_exact(Y), to_exact(G)
    return omega_m2(matmul(T, A), Z).value == omega_m2(A, Z).value / det(T) ** (len(A) + 2)
