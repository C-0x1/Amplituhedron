"""Bridge between symbolic expressions (sympy) and numerical evaluation at sample points."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import mpmath
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng, random_positive_fraction
from amplituhedron.core.status import Provenance, Result, Status

__all__ = [
    "compare_symbolic_numeric",
    "first_failure",
    "lambdify_mp",
    "sample_points",
    "verify_identity",
]
__features__ = ("R45",)

DOMAINS = ("positive", "rational", "unit")
NUMERIC_TOLERANCE = 1e-30


def sample_points(
    variables: Sequence[Any], count: int, seed: int = 0, domain: str = "positive"
) -> list[dict[Any, Fraction]]:
    """Reproducible rational sample points, one dictionary ``{variable: value}`` per point.

    ``domain`` is ``"positive"`` (positive rationals), ``"rational"`` (rationals of either sign) or
    ``"unit"`` (rationals in ``(0, 1]``).

    Examples
    --------
    >>> import sympy
    >>> x = sympy.Symbol("x")
    >>> sample_points([x], 2, seed=1, domain="unit") == sample_points([x], 2, seed=1, domain="unit")
    True
    """
    if domain not in DOMAINS:
        raise ValidationError(f"domain must be one of {DOMAINS}, got {domain!r}")
    rng = make_rng(seed)
    points: list[dict[Any, Fraction]] = []
    for _ in range(count):
        point: dict[Any, Fraction] = {}
        for variable in variables:
            if domain == "positive":
                value = random_positive_fraction(rng)
            elif domain == "rational":
                value = Fraction(int(rng.integers(-9, 10)), int(rng.integers(1, 10)))
            else:
                value = Fraction(int(rng.integers(1, 10)), 10)
            point[variable] = value
        points.append(point)
    return points


def lambdify_mp(expr: Any, variables: Sequence[Any]) -> Callable[..., Any]:
    """A function of the variables that evaluates ``expr`` with mpmath at the current precision.

    Examples
    --------
    >>> import sympy
    >>> x = sympy.Symbol("x")
    >>> float(lambdify_mp(x**2 + 1, [x])(mpmath.mpf(3)))
    10.0
    """
    return sympy.lambdify(list(variables), sympy.sympify(expr), "mpmath")


def _sympy_rational(value: Fraction) -> sympy.Rational:
    return sympy.Rational(value.numerator, value.denominator)


def _mp(value: Fraction) -> mpmath.mpf:
    return mpmath.mpf(value.numerator) / value.denominator


def compare_symbolic_numeric(
    expr: Any,
    fn: Callable[..., Any],
    variables: Sequence[Any],
    count: int = 10,
    seed: int = 0,
    tol: float = 1e-10,
) -> Result[dict[str, Any]]:
    """Compare a sympy expression with a numerical callable at reproducible sample points (numeric).

    The callable receives the sample values as mpmath numbers at 50 digits.

    Examples
    --------
    >>> import sympy
    >>> x = sympy.Symbol("x")
    >>> compare_symbolic_numeric(x**2, lambda t: t * t, [x]).value["agree"]
    True
    """
    fast = lambdify_mp(expr, variables)
    worst = 0.0
    first: dict[str, Any] | None = None
    with mpmath.workdps(50):
        for point in sample_points(variables, count, seed, "positive"):
            values = [_mp(point[v]) for v in variables]
            difference = abs(fast(*values) - mpmath.mpmathify(fn(*values)))
            scale = max(1.0, float(abs(fast(*values))))
            relative = float(difference) / scale
            worst = max(worst, relative)
            if relative > tol and first is None:
                first = {str(v): str(point[v]) for v in variables}
    report = {
        "agree": worst <= tol,
        "max_relative_difference": worst,
        "points": count,
        "first_failure": first,
    }
    return Result(report, Provenance(Status.NUMERIC, "symbolic expression against numerical callable"))


def verify_identity(
    lhs: Any, rhs: Any, variables: Sequence[Any], count: int = 10, seed: int = 0
) -> Result[dict[str, Any]]:
    """Check ``lhs == rhs`` at sample points: exact rational arithmetic first, then mpmath.

    A point where both sides are rational is decided exactly.  Otherwise the difference is
    evaluated at 50 digits and must vanish to ``1e-30``, which is recorded as numeric evidence.  A
    counterexample found exactly is a rigorous disproof and carries status ``exact``.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> verify_identity((x + y) ** 2, x**2 + 2 * x * y + y**2, [x, y]).status.value
    'exact'
    """
    left_expr, right_expr = sympy.sympify(lhs), sympy.sympify(rhs)
    all_exact = True
    counterexample: dict[str, str] | None = None
    exact_counterexample = False
    for point in sample_points(variables, count, seed, "rational"):
        substitution = {v: _sympy_rational(point[v]) for v in variables}
        left = left_expr.subs(substitution)
        right = right_expr.subs(substitution)
        if left.is_Rational and right.is_Rational:
            equal = left == right
        else:
            all_exact = False
            with mpmath.workdps(50):
                gap = abs(sympy.N(left - right, 50))
            equal = float(gap) <= NUMERIC_TOLERANCE
        if not equal:
            counterexample = {str(v): str(point[v]) for v in variables}
            exact_counterexample = bool(left.is_Rational and right.is_Rational)
            break
    holds = counterexample is None
    status = Status.EXACT if (all_exact or exact_counterexample) else Status.NUMERIC
    report = {
        "holds": holds,
        "checked": count,
        "counterexample": counterexample,
        "exact_points": all_exact,
    }
    return Result(report, Provenance(status, "identity check at rational sample points"))


def first_failure(
    lhs: Any, rhs: Any, variables: Sequence[Any], count: int = 10, seed: int = 0
) -> dict[str, str] | None:
    """The first sample point at which ``lhs`` and ``rhs`` differ, or ``None`` when none is found.

    Examples
    --------
    >>> import sympy
    >>> x = sympy.Symbol("x")
    >>> first_failure(x**2, x**3, [x], count=5, seed=3) is not None
    True
    """
    report = verify_identity(lhs, rhs, variables, count, seed).value
    return report["counterexample"]
