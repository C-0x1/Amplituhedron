"""Certified sign decisions for maximal minors: exact decisions and interval enclosures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from amplituhedron.core.errors import DimensionError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import is_exact_input, shape, to_exact
from amplituhedron.numerical.error_propagation import interval_det, to_intervals

__all__ = [
    "certified_sign",
    "certify_positive",
    "certify_with_intervals",
]
__features__ = ("C4",)


def certify_positive(C: Any) -> Result[bool]:
    """Decide exactly whether every maximal minor of a ``k x n`` matrix is strictly positive.

    Floating-point entries are read as the exact rational numbers they store, so the decision is
    exact for those values.  The provenance records which of the two situations applied.

    Examples
    --------
    >>> certify_positive([[1, 1, 1], [0, 1, 2]]).value
    True
    """
    k, n = shape(C)
    if k > n or k == 0:
        raise DimensionError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    rows = to_exact(C)
    positive = all(
        exact_det([[rows[r][c - 1] for c in subset] for r in range(k)]) > 0 for subset in k_subsets(n, k)
    )
    exact_input = is_exact_input(C)
    assumptions: tuple[str, ...] = (
        () if exact_input else ("decided for the binary values stored in the floating-point entries",)
    )
    mode = "exact input" if exact_input else "floating-point input read as its stored rational values"
    provenance = Provenance(
        Status.EXACT,
        "sign of every maximal minor, decided by rational arithmetic",
        assumptions,
        ("Postnikov2006",),
        details={"mode": mode},
    )
    return Result(positive, provenance)


def certified_sign(x: Any) -> str:
    """Classify an interval, or a ``(low, high)`` pair, as positive, negative, zero or undecided.

    Examples
    --------
    >>> certified_sign((1.0, 2.0))
    'positive'
    >>> certified_sign((-1.0, 2.0))
    'undecided'
    """
    low, high = (x.a, x.b) if hasattr(x, "a") and hasattr(x, "b") else x
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    if low == 0 and high == 0:
        return "zero"
    return "undecided"


def certify_with_intervals(C: Any, rel_err: float) -> Result[str]:
    """Certify positivity of all maximal minors when each entry is known only to a relative error.

    Returns ``"CERTIFIED"`` when every interval enclosure of a minor is strictly positive and
    ``"UNDECIDED"`` otherwise.

    Examples
    --------
    >>> certify_with_intervals([[1, 1, 1], [0, 1, 2]], 1e-12).value
    'CERTIFIED'
    >>> certify_with_intervals([[1, 1, 1], [0, 1, 2]], 0.5).value
    'UNDECIDED'
    """
    k, n = shape(C)
    if k > n or k == 0:
        raise DimensionError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    intervals: Sequence[Sequence[Any]] = to_intervals(C, rel_err)
    certified = all(
        certified_sign(interval_det([[intervals[r][c - 1] for c in subset] for r in range(k)])) == "positive"
        for subset in k_subsets(n, k)
    )
    if certified:
        return Result("CERTIFIED", Provenance(Status.CERTIFIED, "interval enclosures of all maximal minors"))
    return Result("UNDECIDED", Provenance(Status.NUMERIC, "interval enclosures of all maximal minors"))
