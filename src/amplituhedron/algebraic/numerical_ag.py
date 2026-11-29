"""Local computations on varieties: Jacobian ranks, Newton refinement and root comparison."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mpmath
import numpy as np
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import rank
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_fraction
from amplituhedron.integrals.polylog import working_digits

__all__ = [
    "exact_vs_numeric_roots",
    "jacobian_rank_at",
    "local_dimension",
    "newton_refine",
    "random_solutions_univariate",
]


def _rules(gens: Sequence[Any], point: Sequence[Any]) -> dict[Any, Any]:
    if len(gens) != len(point):
        raise ValidationError(f"expected {len(gens)} coordinates, got {len(point)}")
    exact = [to_fraction(v) for v in point]
    return {g: sympy.Rational(v.numerator, v.denominator) for g, v in zip(gens, exact)}


def jacobian_rank_at(polys: Sequence[Any], gens: Sequence[Any], point: Sequence[Any]) -> int:
    """Exact rank of the Jacobian matrix of ``polys`` at a rational point."""
    rules = _rules(gens, point)
    rows = []
    for poly in polys:
        e = sympy.sympify(poly)
        row = [sympy.diff(e, g).subs(rules) for g in gens]
        if any(not v.is_Rational for v in row):
            raise ValidationError("the Jacobian is not rational at this point")
        rows.append([to_fraction(f"{v.p}/{v.q}") for v in row])
    return rank(rows) if rows else 0


def local_dimension(polys: Sequence[Any], gens: Sequence[Any], point: Sequence[Any]) -> int:
    """Number of variables minus the Jacobian rank: the tangent-space dimension at ``point``."""
    return len(gens) - jacobian_rank_at(polys, gens, point)


def newton_refine(
    polys: Sequence[Any],
    gens: Sequence[Any],
    start: Sequence[Any],
    steps: int = 10,
    digits: int | None = None,
) -> list[Any]:
    """Refine an approximate solution by Newton's method in multi-precision arithmetic.

    Overdetermined systems use least squares and underdetermined ones the minimum-norm step.
    """
    exprs = [sympy.sympify(p) for p in polys]
    if len(start) != len(gens) or not exprs:
        raise ValidationError("need one starting value per generator and at least one polynomial")
    f = sympy.lambdify(gens, exprs, "mpmath")
    jac = sympy.lambdify(gens, sympy.Matrix(exprs).jacobian(list(gens)), "mpmath")
    with mpmath.workdps(working_digits(digits)):
        x = mpmath.matrix([mpmath.mpmathify(v) for v in start])
        for _ in range(steps):
            values = mpmath.matrix(f(*x))
            J = mpmath.matrix(jac(*x))
            if J.rows >= J.cols:
                step = (
                    mpmath.lu_solve(J.T * J, J.T * values) if J.rows > J.cols else mpmath.lu_solve(J, values)
                )
            else:
                step = J.T * mpmath.lu_solve(J * J.T, values)
            x = x - step
        return [+v for v in x]


def random_solutions_univariate(poly: Any) -> dict[str, list[complex]]:
    """Roots of a univariate polynomial from floating-point and from exact computation.

    Returns the roots found by ``numpy.roots`` and the exact roots of sympy evaluated to 30
    digits, both sorted by real and imaginary part.
    """
    expr = sympy.sympify(poly)
    if len(expr.free_symbols) != 1:
        raise ValidationError("need a non-constant polynomial in one variable")
    p = sympy.Poly(expr)

    def order(z: complex) -> tuple[float, float]:
        return (round(z.real, 9), round(z.imag, 9))

    numeric = sorted((complex(z) for z in np.roots([complex(c) for c in p.all_coeffs()])), key=order)
    exact = sorted((complex(r.evalf(30)) for r in p.all_roots()), key=order)
    return {"numeric": numeric, "exact": exact}


def exact_vs_numeric_roots(poly: Any) -> Result[dict[str, Any]]:
    """Compare floating-point roots with exact ones and report the largest difference (numeric)."""
    roots = random_solutions_univariate(poly)
    remaining = list(roots["exact"])
    worst = 0.0
    for z in roots["numeric"]:
        nearest = min(remaining, key=lambda w: abs(w - z))
        remaining.remove(nearest)
        worst = max(worst, abs(nearest - z))
    report = {**roots, "max_difference": worst, "degree": len(roots["exact"])}
    return Result(report, Provenance(Status.NUMERIC, "numpy companion-matrix roots against exact roots"))
