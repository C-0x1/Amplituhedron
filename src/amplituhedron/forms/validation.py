"""Validators for canonical forms of polytopes: residues, poles, positivity and independence."""

from __future__ import annotations

from typing import Any

import sympy

from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact
from amplituhedron.forms.amplituhedron_k1 import polygon_edge_residue
from amplituhedron.forms.polytope import canonical_function, canonical_function_symbolic, independence_check
from amplituhedron.forms.residues import residue
from amplituhedron.forms.simplex import chart_symbols, interval_form
from amplituhedron.forms.symbolic import denominator_factors
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.tree.cyclic_polytope import gale_facets

__all__ = [
    "no_spurious_poles",
    "positive_inside",
    "triangulation_independent",
    "validate_polygon_form",
    "validation_suite",
]
__features__ = ("R27",)


def validate_polygon_form(Z: Any) -> Result[dict[str, Any]]:
    """Check the defining recursion of the canonical form of a polygon (symbolic, exact).

    Every edge residue must be plus or minus the interval form of the edge, and every leading
    residue at a vertex must be plus or minus one.

    References
    ----------
    [ArkaniHamedBaiLam2017]
    """
    B = to_exact(Z)
    n = len(B)
    edges_ok, leading = {}, {}
    for i in range(1, n + 1):
        edge, keep, ends = polygon_edge_residue(B, i)
        target = interval_form(keep, ends[0], ends[1])
        edges_ok[(i, i % n + 1)] = edge.equals(target) or edge.equals(-target)
        for vertex, end in zip((i, i % n + 1), ends):
            leading[((i, i % n + 1), vertex)] = residue(edge, keep, end).terms.get((), sympy.Integer(0))
    report = {
        "edges": edges_ok,
        "leading_residues": leading,
        "valid": all(edges_ok.values()) and all(abs(v) == 1 for v in leading.values()),
    }
    return Result(report, Provenance(Status.EXACT, "symbolic residues along edges and at vertices"))


def no_spurious_poles(Z: Any, expr: Any = None) -> bool:
    """Check that the reduced denominator contains only facet brackets.

    By default the canonical function of the polytope is tested; pass ``expr`` (a function of
    the chart coordinates ``y1, ..., ym``) to test a single term or another candidate.
    """
    B = to_exact(Z)
    n, m = len(B), len(B[0]) - 1
    y = [sympy.Integer(1), *chart_symbols(m)]
    rows = [[sympy.Rational(v.numerator, v.denominator) for v in row] for row in B]
    facets = [sympy.Matrix([y] + [rows[a - 1] for a in F]).det() for F in gale_facets(n, m)]
    target = canonical_function_symbolic(B) if expr is None else expr
    for factor, _power in denominator_factors(target):
        if not any(sympy.cancel(factor / facet).is_number for facet in facets if facet != 0):
            return False
    return True


def positive_inside(Z: Any, samples: int = 50, seed: int = 0) -> bool:
    """Check that the canonical function is positive at seeded interior points (exact values)."""
    B = to_exact(Z)
    for sample in sample_many(1, len(B), samples, "wide", seed):
        Y = [sum(c * row[j] for c, row in zip(sample.matrix[0], B)) for j in range(len(B[0]))]
        if canonical_function(Y, B) <= 0:
            return False
    return True


def triangulation_independent(Y: Any, Z: Any) -> bool:
    """Check that the fans from all vertices give one value at ``Y`` (exact)."""
    return bool(independence_check(Y, Z).value["independent"])


def validation_suite(Z: Any, samples: int = 25, seed: int = 0) -> Result[dict[str, Any]]:
    """Run every validator that applies to the polytope with vertices the rows of ``Z``.

    The symbolic checks are exact; positivity is verified on sampled points only, so the
    combined status is ``numeric``.
    """
    B = to_exact(Z)
    centre = [sum((i + 2) * v for i, v in enumerate(col)) for col in zip(*B)]
    report: dict[str, Any] = {
        "no_spurious_poles": no_spurious_poles(B),
        "positive_inside": positive_inside(B, samples, seed),
        "triangulation_independent": triangulation_independent(centre, B),
    }
    if len(B[0]) == 3 and all(row[0] != 0 for row in B):
        report["polygon_recursion"] = bool(validate_polygon_form(B).value["valid"])
    report["passed"] = all(report.values())
    exact = Provenance(Status.EXACT, "symbolic denominators and residues")
    sampled = Provenance(Status.NUMERIC, "positivity at sampled points", (f"{samples} sample point(s)",))
    return Result(report, exact.combine(sampled))
