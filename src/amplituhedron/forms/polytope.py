r"""Canonical functions of convex polytopes (the :math:`k = 1` amplituhedron).

The canonical function is the sum of the simplex functions of any triangulation.  Individual
terms have poles on hyperplanes that are not facets (spurious poles); these cancel in the sum, and
the result does not depend on the triangulation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.forms.exterior import DifferentialForm
from amplituhedron.forms.simplex import chart_symbols, simplex_function, simplex_function_symbolic
from amplituhedron.tree.cyclic_polytope import fan_triangulation, gale_facets

__all__ = [
    "canonical_form",
    "canonical_function",
    "canonical_function_symbolic",
    "independence_check",
    "spurious_poles",
]
__features__ = ("C3",)


def canonical_function(Y: Any, Z: Any, simplices: Iterable[Sequence[int]] | None = None) -> Fraction:
    """Canonical function of the convex hull of the rows of ``Z`` at ``Y`` (exact).

    With explicit ``simplices`` their functions are summed, and a point on a spurious pole
    raises :class:`DegeneracyError`.  By default fan triangulations from the vertices
    ``1, 2, ...`` are tried in order until one has no pole at ``Y``.

    References
    ----------
    [ArkaniHamedBaiLam2017]

    Examples
    --------
    >>> canonical_function((15, 40, 130), [[1, t, t * t] for t in range(5)])
    Fraction(13, 18000)
    """
    B = to_exact(Z)
    if simplices is not None:
        return sum((simplex_function(Y, B, s) for s in simplices), Fraction(0))
    n, m = len(B), len(B[0]) - 1
    for ref in range(1, n + 1):
        try:
            return sum((simplex_function(Y, B, s) for s in fan_triangulation(n, m, ref)), Fraction(0))
        except DegeneracyError:
            continue
    raise DegeneracyError(
        "Y lies on a spurious pole of every fan triangulation, so it is not a generic point"
    )


def canonical_function_symbolic(Z: Any, ref: int = 1) -> Any:
    """The canonical function on ``Y = (1, y1, ..., ym)`` as a reduced rational function."""
    B = to_exact(Z)
    n, m = len(B), len(B[0]) - 1
    total = sum(simplex_function_symbolic(B, s) for s in fan_triangulation(n, m, ref))
    return sympy.factor(sympy.cancel(sympy.together(total)))


def canonical_form(Z: Any) -> DifferentialForm:
    """The canonical form in the chart ``Y = (1, y1, ..., ym)``."""
    m = len(to_exact(Z)[0]) - 1
    return DifferentialForm(chart_symbols(m), {tuple(range(m)): canonical_function_symbolic(Z)})


def spurious_poles(Z: Any, ref: int = 1) -> list[Subset]:
    """Label sets of the brackets that occur in terms of the fan at ``ref`` but are not facets."""
    B = to_exact(Z)
    n, m = len(B), len(B[0]) - 1
    facets = set(gale_facets(n, m))
    found = {S for s in fan_triangulation(n, m, ref) for S in combinations(s, m)}
    return sorted(found - facets)


def independence_check(Y: Any, Z: Any) -> Result[dict[str, Any]]:
    """Evaluate the canonical function with the fan from every vertex and compare (exact).

    Fans with a spurious pole at ``Y`` are reported with the value ``None``.
    """
    B = to_exact(Z)
    n, m = len(B), len(B[0]) - 1
    values: dict[int, Fraction | None] = {}
    for ref in range(1, n + 1):
        try:
            values[ref] = canonical_function(Y, B, fan_triangulation(n, m, ref))
        except DegeneracyError:
            values[ref] = None
    finite = [v for v in values.values() if v is not None]
    report = {
        "values": values,
        "independent": len(set(finite)) <= 1,
        "value": finite[0] if finite else None,
        "spurious": [ref for ref, v in values.items() if v is None],
    }
    return Result(report, Provenance(Status.EXACT, "fan triangulations from every vertex"))
