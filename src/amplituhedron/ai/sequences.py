"""Closed-form guesses for integer sequences, each candidate checked on held-out terms.

:func:`guess_closed_form` searches four families in a fixed order and returns the first one that
reproduces every term it did not use to fit:

1. polynomials in ``n`` of the lowest degree that interpolate exactly;
2. exponentials ``a * b**n + c`` with a rational ratio ``b``;
3. binomial families ``a * binomial(2n + s, n + t)`` for a few fixed shifts;
4. a small built-in table of closed forms without free parameters.

Every candidate is checked against the last two terms, which are never used for fitting, and
against every other term that the fit did not use. The returned expression is a sympy
expression in the symbol ``n``. The result is always labelled ``conjectural``: a sequence of a few
terms can fit more than one closed form, and matching the data does not prove the formula.

Examples
--------
>>> guess_closed_form([1, 4, 9, 16, 25]).value["expression_text"]
'n**2'
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_fraction

__all__ = ["MIN_TERMS", "extend", "guess_closed_form"]
__features__ = ("AI53",)

MIN_TERMS = 5
"""Fewest terms accepted: a degree-two fit needs three points plus two held-out terms."""

_N = sympy.Symbol("n")
_METHOD = (
    "closed-form search: exact polynomial interpolation, exponential a*b**n + c,"
    " binomial families and a built-in table; candidates checked on held-out terms"
)
_ASSUMPTION = "the sequence is one of the families that were searched"


@dataclass(frozen=True)
class _Candidate:
    family: str
    expression: Any
    parameters: dict[str, str]
    free_parameters: int
    details: dict[str, Any] = field(default_factory=dict)


def _check_start(start: int) -> None:
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValidationError(f"start must be a non-negative integer, got {start!r}")


def _as_terms(seq: Sequence[Any]) -> list[Fraction]:
    values = [to_fraction(x) for x in seq]
    if len(values) < MIN_TERMS:
        raise ValidationError(f"need at least {MIN_TERMS} terms, got {len(values)}")
    return values


def _rational(value: Fraction) -> Any:
    return sympy.Rational(value.numerator, value.denominator)


def _polynomial(values: list[Fraction], start: int) -> _Candidate | None:
    """The lowest-degree polynomial through the first ``d + 1`` terms that reproduces every term."""
    xs = [start + i for i in range(len(values))]
    for degree in range(len(values) - 2):
        points = [(xs[i], _rational(values[i])) for i in range(degree + 1)]
        expression = sympy.expand(sympy.interpolate(points, _N))
        if all(expression.subs(_N, xs[i]) == _rational(values[i]) for i in range(len(values))):
            return _Candidate(
                "polynomial",
                expression,
                {"degree": str(degree)},
                degree + 1,
                {"fitted_terms": degree + 1},
            )
    return None


def _exponential(values: list[Fraction], start: int) -> _Candidate | None:
    """``a * b**n + c``: the successive differences must have one constant ratio ``b``."""
    diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    if diffs[0] == 0:
        return None
    ratio = diffs[1] / diffs[0]
    if ratio in (0, 1) or any(diffs[i + 1] != ratio * diffs[i] for i in range(len(diffs) - 1)):
        return None
    scale = diffs[0] / ((ratio - 1) * ratio**start)
    shift = values[0] - scale * ratio**start
    if any(scale * ratio ** (start + i) + shift != values[i] for i in range(len(values))):
        return None  # pragma: no cover - the constant ratio already forces this identity
    expression = _rational(scale) * _rational(ratio) ** _N + _rational(shift)
    return _Candidate(
        "exponential",
        sympy.expand(expression),
        {"ratio": str(ratio), "scale": str(scale), "shift": str(shift)},
        3,
    )


_BINOMIAL: tuple[tuple[str, Callable[[Any], Any], Callable[[int], int]], ...] = (
    ("binomial(2n, n)", lambda n: sympy.binomial(2 * n, n), lambda n: math.comb(2 * n, n)),
    ("binomial(2n+1, n)", lambda n: sympy.binomial(2 * n + 1, n), lambda n: math.comb(2 * n + 1, n)),
    ("binomial(2n, n+1)", lambda n: sympy.binomial(2 * n, n + 1), lambda n: math.comb(2 * n, n + 1)),
    ("binomial(3n, n)", lambda n: sympy.binomial(3 * n, n), lambda n: math.comb(3 * n, n)),
)


def _fibonacci_int(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


_SQRT5 = sympy.sqrt(5)
_TABLE: tuple[tuple[str, Any, Callable[[int], int]], ...] = (
    ("factorial", sympy.factorial(_N), math.factorial),
    ("catalan", sympy.binomial(2 * _N, _N) / (_N + 1), lambda n: math.comb(2 * n, n) // (n + 1)),
    (
        "fibonacci",
        (((1 + _SQRT5) / 2) ** _N - ((1 - _SQRT5) / 2) ** _N) / _SQRT5,
        _fibonacci_int,
    ),
    ("n*2**n", _N * 2**_N, lambda n: n * 2**n),
    ("n**n", _N**_N, lambda n: n**n),
)


def _binomial(values: list[Fraction], start: int) -> _Candidate | None:
    for name, expr_of, int_of in _BINOMIAL:
        base = int_of(start)
        if base == 0:
            continue
        scale = values[0] / base
        if all(values[i] == scale * int_of(start + i) for i in range(len(values))):
            return _Candidate(
                "binomial",
                sympy.expand(_rational(scale) * expr_of(_N)),
                {"family": name, "scale": str(scale)},
                1,
            )
    return None


def _table(values: list[Fraction], start: int) -> _Candidate | None:
    for name, expression, int_of in _TABLE:
        if all(values[i] == int_of(start + i) for i in range(len(values))):
            return _Candidate("table", expression, {"entry": name}, 0)
    return None


_SEARCHES = (_polynomial, _exponential, _binomial, _table)


def guess_closed_form(seq: Sequence[Any], start: int = 1) -> Result[dict[str, Any]]:
    r"""Guess a closed form ``f(n)`` for the terms ``seq`` where ``seq[0]`` is the term ``f(start)``.

    The value is a dictionary with the keys ``family`` (``None`` when nothing matched),
    ``expression`` (a sympy expression in ``n`` or ``None``), ``expression_text``, ``parameters``,
    ``free_parameters``, ``checked_terms`` (the terms that confirm the guess beyond its free
    parameters) and ``held_out`` (the last two terms, which were never used for fitting).

    Parameters
    ----------
    seq
        At least :data:`MIN_TERMS` exact numbers.
    start
        The index ``n`` of the first term.

    Examples
    --------
    >>> result = guess_closed_form([3, 7, 15, 31, 63])
    >>> result.value["family"], result.value["expression_text"]
    ('exponential', '2*2**n - 1')
    >>> result.status.value
    'conjectural'
    """
    _check_start(start)
    values = _as_terms(seq)
    found: _Candidate | None = None
    for search in _SEARCHES:
        found = search(values, start)
        if found is not None:
            break
    expression = None if found is None else found.expression
    free = 0 if found is None else found.free_parameters
    value: dict[str, Any] = {
        "family": None if found is None else found.family,
        "expression": expression,
        "expression_text": None if expression is None else str(expression),
        "parameters": {} if found is None else dict(found.parameters),
        "free_parameters": free,
        "checked_terms": len(values) - free,
        "held_out": [str(values[-2]), str(values[-1])],
        "start": start,
        "terms": len(values),
    }
    provenance = Provenance(
        Status.CONJECTURAL,
        _METHOD,
        assumptions=(_ASSUMPTION,),
        details={"checked_terms": value["checked_terms"], "free_parameters": free},
    )
    return Result(value, provenance)


def extend(seq: Sequence[Any], formula: Any, count: int, start: int = 1) -> Result[list[Fraction]]:
    """Predict the next ``count`` terms of ``seq`` from a formula in ``n``.

    ``formula`` may be a sympy expression, a string such as ``"n**2"``, or the ``value`` dictionary
    returned by :func:`guess_closed_form`. The formula is not re-checked against ``seq``; use
    :func:`guess_closed_form` for that. The predictions are labelled ``conjectural``.

    Examples
    --------
    >>> extend([1, 4, 9], "n**2", 2).value
    [Fraction(16, 1), Fraction(25, 1)]
    """
    if count < 0:
        raise ValidationError(f"count must be non-negative, got {count}")
    _check_start(start)
    values = [to_fraction(x) for x in seq]
    expression = _as_expression(formula)
    predictions: list[Fraction] = []
    first = start + len(values)
    for index in range(first, first + count):
        exact = sympy.simplify(sympy.radsimp(sympy.expand(expression.subs(_N, index))))
        if not exact.is_Rational:
            raise ValidationError(f"the formula does not give a rational value at n = {index}")
        predictions.append(Fraction(int(exact.p), int(exact.q)))
    provenance = Provenance(
        Status.CONJECTURAL,
        "predictions from a guessed formula",
        assumptions=(_ASSUMPTION,),
    )
    return Result(predictions, provenance)


def _as_expression(formula: Any) -> Any:
    if isinstance(formula, dict):
        if formula.get("expression") is None:
            raise ValidationError("the guessed result contains no formula")
        formula = formula["expression"]
    if isinstance(formula, str):
        return sympy.sympify(formula, locals={"n": _N})
    if isinstance(formula, sympy.Basic):
        return formula
    raise ValidationError(f"formula must be a sympy expression, a string or a guess, got {type(formula)}")
