"""Utilities for rational expressions: factored forms, exact evaluation and equality tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_fraction

__all__ = [
    "denominator_factors",
    "expressions_equal",
    "lambdify_exact",
    "numerator_degree",
    "together_factored",
]


def _reduced(expr: Any) -> tuple[Any, Any]:
    return sympy.fraction(sympy.cancel(sympy.together(sympy.sympify(expr))))


def together_factored(expr: Any) -> Any:
    """The expression over a common denominator, reduced and factored."""
    return sympy.factor(sympy.cancel(sympy.together(sympy.sympify(expr))))


def denominator_factors(expr: Any) -> list[tuple[Any, int]]:
    """Irreducible factors of the reduced denominator with their multiplicities.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> denominator_factors(1 / x + 1 / (x * y**2))
    [(x, 1), (y, 2)]
    """
    factors = sympy.factor_list(_reduced(expr)[1])[1]
    return sorted(((f, int(p)) for f, p in factors), key=lambda item: str(item[0]))


def numerator_degree(expr: Any, variables: Sequence[Any]) -> int:
    """Total degree of the reduced numerator in the given variables."""
    numerator = _reduced(expr)[0]
    if numerator == 0:
        raise ValidationError("the zero expression has no numerator degree")
    return int(sympy.Poly(numerator, *variables).total_degree())


def lambdify_exact(expr: Any, variables: Sequence[Any]) -> Callable[..., Fraction]:
    """A function evaluating a rational expression exactly at rational arguments.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> lambdify_exact(x / (x + y), (x, y))(1, "1/2")
    Fraction(2, 3)
    """
    e = sympy.sympify(expr)
    symbols = tuple(variables)

    def evaluate(*values: Any) -> Fraction:
        if len(values) != len(symbols):
            raise ValidationError(f"expected {len(symbols)} argument(s), got {len(values)}")
        exact = [to_fraction(v) for v in values]
        rules = {s: sympy.Rational(v.numerator, v.denominator) for s, v in zip(symbols, exact)}
        value = e.subs(rules)
        if not value.is_Rational:  # nsimplify can rewrite a large rational as a product, so it is a fallback
            value = sympy.nsimplify(value)
        if not value.is_Rational:
            raise ValidationError(f"the value {value} is not a rational number")
        return Fraction(int(value.p), int(value.q))

    return evaluate


def expressions_equal(
    e1: Any, e2: Any, variables: Sequence[Any] | None = None, trials: int = 5, seed: int = 0
) -> Result[bool]:
    """Decide whether two expressions are equal, reporting how the answer was obtained.

    A symbolic simplification of the difference to zero, or an exact rational evaluation at
    which the two differ, settles the question with status ``exact``.  Otherwise the
    expressions are compared at ``trials`` seeded random rational points and the outcome is
    reported as ``numeric`` evidence.
    """
    difference = sympy.sympify(e1) - sympy.sympify(e2)
    if sympy.simplify(difference) == 0:
        return Result(True, Provenance(Status.EXACT, "symbolic simplification of the difference"))
    symbols = tuple(variables) if variables is not None else tuple(sorted(difference.free_symbols, key=str))
    rng = make_rng(seed)
    agreed, attempts = 0, 0
    while agreed < trials and attempts < 20 * max(trials, 1):
        attempts += 1
        point = {s: sympy.Rational(int(rng.integers(1, 50)), int(rng.integers(1, 50))) for s in symbols}
        value = difference.subs(point)
        if value.has(sympy.zoo, sympy.nan, sympy.oo):
            continue
        if value.is_Rational:
            if value != 0:
                note = (f"the expressions differ at {point}",)
                return Result(False, Provenance(Status.EXACT, "exact evaluation at a point", note))
        elif abs(complex(value.evalf(40))) > 1e-25:
            return Result(False, Provenance(Status.NUMERIC, "high-precision evaluation at a point"))
        agreed += 1
    note = (f"agreement at {agreed} random point(s); simplification did not prove equality",)
    return Result(True, Provenance(Status.NUMERIC, "evaluation at random points", note))
