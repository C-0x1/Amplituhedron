"""Precision doubling: raise the working precision until two successive evaluations agree."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mpmath

from amplituhedron.core.errors import PrecisionError, ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.numerical.precision import det_mp, digits_of_agreement, working_precision

__all__ = [
    "adaptive_det",
    "adaptive_evaluate",
    "adaptive_sign",
    "precision_needed",
]
__features__ = ("R36",)


def _evaluate(fn: Callable[[int], Any], digits: int) -> mpmath.mpf:
    with working_precision(digits):
        return +mpmath.mpf(fn(digits))


def adaptive_evaluate(
    fn: Callable[[int], Any],
    target_digits: int = 15,
    start: int = 20,
    max_digits: int = 640,
    method: str = "adaptive precision doubling",
) -> Result[mpmath.mpf]:
    """Evaluate ``fn`` at doubling precisions until two successive values agree to ``target_digits``.

    ``fn`` receives the number of digits and must compute at the current working precision.
    The returned provenance lists every precision that was tried.

    Raises
    ------
    PrecisionError
        If agreement is not reached before the precision would exceed ``max_digits``.

    Examples
    --------
    >>> result = adaptive_evaluate(lambda p: mpmath.mpf(1) / 3)
    >>> result.status.value
    'numeric'
    """
    if start < 2 or max_digits < 2 * start or target_digits < 1:
        raise ValidationError("need start >= 2, max_digits >= 2 * start and target_digits >= 1")
    tried = [start]
    p = start
    while 2 * p <= max_digits:
        q = 2 * p
        a = _evaluate(fn, p)
        b = _evaluate(fn, q)
        if q not in tried:
            tried.append(q)
        agreement = digits_of_agreement(a, b)
        if agreement >= target_digits:
            details = {"precisions": tried, "agreement_digits": agreement, "target_digits": target_digits}
            return Result(b, Provenance(Status.NUMERIC, method, details=details))
        p = q
    raise PrecisionError(
        f"no agreement to {target_digits} digits with at most {max_digits} working digits (tried {tried})"
    )


def adaptive_det(
    M: Any, target_digits: int = 15, start: int = 20, max_digits: int = 640
) -> Result[mpmath.mpf]:
    """Determinant of a square matrix to at least ``target_digits`` correct digits (numeric status).

    Examples
    --------
    >>> from fractions import Fraction
    >>> float(adaptive_det([[Fraction(1, 2), 0], [0, 4]]).value)
    2.0
    """
    return adaptive_evaluate(
        lambda digits: det_mp(M, digits=digits),
        target_digits=target_digits,
        start=start,
        max_digits=max_digits,
        method="adaptive determinant by precision doubling",
    )


def adaptive_sign(
    fn: Callable[[int], Any], target_digits: int = 15, start: int = 20, max_digits: int = 640
) -> Result[str]:
    """Sign of a real quantity, certified by precision doubling, or ``"undetermined"``.

    The sign is reported only when the value is nonzero and agrees across two precisions to
    ``target_digits``.  This is a numerical argument, not a rigorous enclosure, so the status is numeric.

    Examples
    --------
    >>> adaptive_sign(lambda p: mpmath.mpf(-2) / 7).value
    'negative'
    >>> adaptive_sign(lambda p: mpmath.mpf(0)).value
    'undetermined'
    """
    try:
        value = adaptive_evaluate(
            fn, target_digits, start, max_digits, method="adaptive sign by precision doubling"
        )
    except PrecisionError:
        verdict = "undetermined"
        return Result(verdict, Provenance(Status.NUMERIC, "adaptive sign by precision doubling"))
    number = value.value
    if number > 0:
        verdict = "positive"
    elif number < 0:
        verdict = "negative"
    else:
        verdict = "undetermined"
    return Result(verdict, value.provenance)


def precision_needed(
    fn: Callable[[int], Any], target_digits: int = 15, start: int = 20, max_digits: int = 640
) -> int:
    """Smallest precision in the doubling sequence at which ``fn`` agrees with its doubled evaluation.

    Examples
    --------
    >>> precision_needed(lambda p: mpmath.mpf(2) ** 0.5)
    40
    """
    result = adaptive_evaluate(fn, target_digits, start, max_digits)
    details = result.provenance.details or {}
    return int(details["precisions"][-1])
