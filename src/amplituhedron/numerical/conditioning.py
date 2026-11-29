"""Condition numbers of matrices and of their maximal minors."""

from __future__ import annotations

from typing import Any

import mpmath
import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import Subset, shape, to_float
from amplituhedron.numerical.precision import to_mp_matrix, working_precision

__all__ = [
    "condition_number",
    "condition_number_mp",
    "conditioning_report",
    "is_ill_conditioned",
    "minor_condition",
    "worst_conditioned_minor",
]
__features__ = ("R34",)

DEFAULT_THRESHOLD = 1e12


def condition_number(M: Any, p: Any = 2) -> float:
    """Condition number of a matrix in the ``p`` norm (the spectral norm by default).

    The computation runs in double precision, so a value near or above ``1e16`` is itself unreliable;
    use :func:`condition_number_mp` there.

    Examples
    --------
    >>> condition_number([[1, 0], [0, 1]])
    1.0
    """
    A = to_float(M)
    if A.size == 0:
        raise ValidationError("the condition number of an empty matrix is undefined")
    return float(np.linalg.cond(A, p))


def condition_number_mp(M: Any, digits: int = 50) -> float:
    """Spectral condition number computed with ``digits`` decimal digits from the given entries.

    The ratio of the largest to the smallest singular value.  With exact rational entries and enough
    digits the result is correct to double precision even when the matrix is singular in floats.

    Examples
    --------
    >>> from fractions import Fraction
    >>> round(condition_number_mp([[1, Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 3)]]), 6)
    19.281470
    """
    rows, cols = shape(M)
    if rows == 0 or cols == 0:
        raise ValidationError("the condition number of an empty matrix is undefined")
    with working_precision(digits):
        singular = [abs(value) for value in mpmath.svd_r(to_mp_matrix(M), compute_uv=False)]
        smallest = min(singular)
        if smallest == 0:
            return float("inf")
        return float(max(singular) / smallest)


def minor_condition(C: Any, I: Subset) -> float:
    """Condition number of the square block formed by the columns ``I`` (1-based) of a ``k x n`` matrix."""
    k, n = shape(C)
    if len(I) != k or any(not 1 <= c <= n for c in I) or len(set(I)) != k:
        raise ValidationError(f"{I} is not a set of {k} distinct columns of a {k} x {n} matrix")
    A = to_float(C)
    return condition_number(A[:, [c - 1 for c in I]])


def worst_conditioned_minor(C: Any) -> tuple[Subset, float]:
    """The column subset whose square block of a ``k x n`` matrix has the largest condition number.

    Examples
    --------
    >>> subset, value = worst_conditioned_minor([[1, 0, 1], [0, 1, 1]])
    >>> subset, round(value, 6)
    ((1, 3), 2.618034)
    """
    k, n = shape(C)
    if k > n or k == 0:
        raise ValidationError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    best: tuple[Subset, float] | None = None
    for subset in k_subsets(n, k):
        value = minor_condition(C, subset)
        if best is None or value > best[1]:
            best = (subset, value)
    if best is None:
        raise ValidationError("no column subsets to examine")
    return best


def is_ill_conditioned(M: Any, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """Whether the spectral condition number of ``M`` exceeds ``threshold``.

    Examples
    --------
    >>> is_ill_conditioned([[1, 0], [0, 1e-15]])
    True
    """
    return condition_number(M) > threshold


def conditioning_report(C: Any) -> Result[dict[str, Any]]:
    """Worst maximal minor, its condition number and whether it exceeds the default threshold (numeric)."""
    k, n = shape(C)
    subset, value = worst_conditioned_minor(C)
    report = {
        "shape": (k, n),
        "worst_minor": subset,
        "condition": value,
        "threshold": DEFAULT_THRESHOLD,
        "ill_conditioned": value > DEFAULT_THRESHOLD,
    }
    return Result(report, Provenance(Status.NUMERIC, "spectral condition numbers of maximal minors"))
