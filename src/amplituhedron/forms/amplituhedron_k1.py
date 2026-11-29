r"""The canonical function of the :math:`k = 1` amplituhedron with its provenance."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact
from amplituhedron.forms.exterior import DifferentialForm
from amplituhedron.forms.polytope import canonical_form, canonical_function, canonical_function_symbolic
from amplituhedron.forms.residues import residue_along
from amplituhedron.forms.simplex import chart_symbols, interval_form
from amplituhedron.forms.triangulations import bcfw_m4, fan

__all__ = [
    "facet_residue_check_m2",
    "nmhv_from_r_invariants",
    "omega_k1",
    "omega_k1_symbolic",
    "polygon_edge_residue",
]
__features__ = ("C3",)


def omega_k1(Y: Any, Z: Any, ref: int | None = None) -> Result[Fraction]:
    """Canonical function of the cyclic polytope with vertices the rows of ``Z`` at ``Y``.

    With ``ref=None`` a reference vertex whose fan has no spurious pole at ``Y`` is chosen
    automatically; otherwise the fan from ``ref`` is used.

    References
    ----------
    [ArkaniHamedBaiLam2017], [ArkaniHamedTrnka2014]
    """
    B = to_exact(Z)
    simplices = None if ref is None else fan(len(B), len(B[0]) - 1, ref)
    provenance = Provenance(
        Status.THEOREM,
        "sum of simplex functions over a fan triangulation",
        assumptions=("Z has positive ordered maximal minors",),
        references=("ArkaniHamedBaiLam2017",),
    )
    return Result(canonical_function(Y, B, simplices), provenance)


def omega_k1_symbolic(Z: Any) -> Any:
    """The canonical function on ``Y = (1, y1, ..., ym)`` as a reduced rational function."""
    return canonical_function_symbolic(Z)


def nmhv_from_r_invariants(Y: Any, Z: Any) -> Fraction:
    r"""The :math:`m = 4` function as the BCFW sum of R-invariants :math:`[1\, i\, i{+}1\, j\, j{+}1]`."""
    B = to_exact(Z)
    if len(B[0]) != 5:
        raise ValidationError("R-invariants need external data with five columns (k = 1, m = 4)")
    return canonical_function(Y, B, bcfw_m4(len(B)))


def polygon_edge_residue(Z: Any, i: int) -> tuple[DifferentialForm, Any, tuple[Any, Any]]:
    """Residue of a polygon form along the edge ``(i, i + 1)``.

    Returns the residue as a 1-form, the chart coordinate that parameterises the edge (the first
    one, or the second for a vertical edge) and the values of that coordinate at the vertices
    ``i`` and ``i + 1``.  The first coordinate of both vertices must be non-zero.
    """
    B = to_exact(Z)
    n = len(B)
    if len(B[0]) != 3 or not 1 <= i <= n:
        raise ValidationError("this check needs a polygon (three columns) and an edge label in 1..n")
    j = i % n + 1
    y1, y2 = chart_symbols(2)
    p = [sympy.Rational(v.numerator, v.denominator) for v in B[i - 1]]
    q = [sympy.Rational(v.numerator, v.denominator) for v in B[j - 1]]
    if p[0] == 0 or q[0] == 0:
        raise ValidationError("the chart Y = (1, y1, y2) needs vertices with a non-zero first coordinate")
    line = sympy.Matrix([[1, y1, y2], p, q]).det()
    a, b = (p[1] / p[0], q[1] / q[0]), (p[2] / p[0], q[2] / q[0])
    keep, drop, ends = (y1, y2, a) if a[0] != a[1] else (y2, y1, b)
    return residue_along(canonical_form(B), line, drop), keep, ends


def facet_residue_check_m2(Z: Any, i: int) -> bool:
    """Check that the residue of a polygon form along the edge ``(i, i + 1)`` is its interval form.

    The residue must equal plus or minus the canonical form of the interval between the two
    vertices, in the coordinate chosen by :func:`polygon_edge_residue`.
    """
    edge, keep, ends = polygon_edge_residue(Z, i)
    target = interval_form(keep, ends[0], ends[1])
    return edge.equals(target) or edge.equals(-target)
