"""Positivity verification for points of the Grassmannian.

Pluecker coordinates are projective, so a point is totally positive when all its maximal minors
are non-zero and share one sign, and totally non-negative when the non-zero ones share one sign.
"""

from __future__ import annotations

from enum import StrEnum
from fractions import Fraction
from typing import Any

from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import Subset, is_exact_input
from amplituhedron.grassmannian.minors import maximal_minors

__all__ = [
    "Positivity",
    "classify",
    "is_totally_nonnegative",
    "is_totally_positive",
    "positivity_report",
    "vanishing_minors",
    "violations",
]
__features__ = ("C1",)


class Positivity(StrEnum):
    """Positivity class of a point."""

    TOTALLY_POSITIVE = "totally-positive"
    TOTALLY_NONNEGATIVE = "totally-nonnegative"
    NOT_POSITIVE = "not-positive"


def _global_sign(values: list[Fraction]) -> int:
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    return 1 if pos >= neg else -1


def classify(C: Any) -> Positivity:
    """Classify a matrix by the signs of its maximal minors (exact).

    Examples
    --------
    >>> classify([[1, 0, -1, -2], [0, 1, 3, 4]]).value
    'totally-positive'
    >>> classify([[1, 1, 0, 0], [0, 0, 1, 1]]).value
    'totally-nonnegative'
    """
    values = list(maximal_minors(C).values())
    if all(v > 0 for v in values) or all(v < 0 for v in values):
        return Positivity.TOTALLY_POSITIVE
    if all(v >= 0 for v in values) or all(v <= 0 for v in values):
        return Positivity.TOTALLY_NONNEGATIVE
    return Positivity.NOT_POSITIVE


def is_totally_positive(C: Any) -> bool:
    """Return ``True`` when all maximal minors are non-zero with one common sign."""
    return classify(C) is Positivity.TOTALLY_POSITIVE


def is_totally_nonnegative(C: Any) -> bool:
    """Return ``True`` when the non-zero maximal minors share one sign."""
    return classify(C) is not Positivity.NOT_POSITIVE


def violations(C: Any) -> list[tuple[Subset, Fraction]]:
    """Minors whose sign is opposite to the majority sign."""
    minors = maximal_minors(C)
    sign = _global_sign(list(minors.values()))
    return [(I, v) for I, v in minors.items() if v * sign < 0]


def vanishing_minors(C: Any) -> list[Subset]:
    """Subsets whose maximal minor is zero."""
    return [I for I, v in maximal_minors(C).items() if v == 0]


def positivity_report(C: Any) -> Result[dict[str, Any]]:
    """Full exact positivity report with provenance.

    Returns
    -------
    Result
        Keys: ``classification``, ``num_minors``, ``num_zero``, ``min_abs_nonzero``,
        ``global_sign`` and ``violations``.  Status: exact.
    """
    minors = maximal_minors(C)
    values = list(minors.values())
    nonzero = [abs(v) for v in values if v != 0]
    report = {
        "classification": classify(C).value,
        "num_minors": len(values),
        "num_zero": len(values) - len(nonzero),
        "min_abs_nonzero": min(nonzero) if nonzero else None,
        "global_sign": _global_sign(values),
        "violations": violations(C),
    }
    assumptions = (
        ()
        if is_exact_input(C)
        else ("floating-point entries were converted to the exact rationals they store",)
    )
    return Result(
        report, Provenance(Status.EXACT, "signs of all maximal minors", assumptions, ("Postnikov2006",))
    )
