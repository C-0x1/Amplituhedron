"""Arbitrary-precision evaluation of determinants and maximal minors, with explicit working precision."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from typing import Any

import mpmath

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import Subset, shape, to_exact
from amplituhedron.integrals.polylog import working_digits

__all__ = [
    "det_mp",
    "digits_of_agreement",
    "maximal_minors_mp",
    "minor_errors",
    "to_mp_matrix",
    "working_precision",
]
__features__ = ("R33",)


@contextmanager
def working_precision(digits: int) -> Iterator[int]:
    """Run the enclosed block with ``digits`` decimal digits; the previous setting is restored on exit.

    Examples
    --------
    >>> import mpmath
    >>> before = mpmath.mp.dps
    >>> with working_precision(30) as p:
    ...     p
    30
    >>> mpmath.mp.dps == before
    True
    """
    if digits < 1:
        raise ValidationError("the working precision must be at least one digit")
    with mpmath.workdps(int(digits)):
        yield int(digits)


def _mp_value(x: Any) -> mpmath.mpf:
    """Convert an exact rational or a float-like number to ``mpf`` at the current precision."""
    if isinstance(x, Fraction):
        return mpmath.mpf(x.numerator) / x.denominator
    return +mpmath.mpf(x)


def to_mp_matrix(M: Any) -> mpmath.matrix:
    """The matrix with every entry converted to ``mpf`` at the current working precision.

    Exact entries are rounded once, when they enter the computation.
    """
    rows = to_exact(M)
    return mpmath.matrix([[_mp_value(x) for x in row] for row in rows])


def det_mp(M: Any, digits: int | None = None) -> mpmath.mpf:
    """Determinant of a square matrix computed with ``digits`` decimal digits.

    Examples
    --------
    >>> from fractions import Fraction
    >>> float(det_mp([[Fraction(1, 2), 0], [0, 4]], digits=30))
    2.0
    """
    rows, cols = shape(M)
    if rows != cols:
        raise ValidationError(f"the determinant needs a square matrix, got {rows} x {cols}")
    with working_precision(working_digits(digits)):
        return +mpmath.det(to_mp_matrix(M))


def maximal_minors_mp(C: Any, digits: int | None = None) -> dict[Subset, mpmath.mpf]:
    """All maximal minors of a ``k x n`` matrix, indexed by 1-based column subsets, at ``digits`` digits."""
    k, n = shape(C)
    if k > n or k == 0:
        raise ValidationError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    with working_precision(working_digits(digits)):
        M = to_mp_matrix(C)
        minors: dict[Subset, mpmath.mpf] = {}
        for subset in k_subsets(n, k):
            block = mpmath.matrix([[M[r, c - 1] for c in subset] for r in range(k)])
            minors[subset] = +mpmath.det(block)
        return minors


def minor_errors(C: Any, digits: int | None = None) -> dict[Subset, mpmath.mpf]:
    """Absolute difference between the multi-precision maximal minors and the exact ones.

    The exact minors are computed with rational arithmetic on the stored values of ``C``.
    """
    k, n = shape(C)
    rows = to_exact(C)
    exact = {
        subset: exact_det([[rows[r][c - 1] for c in subset] for r in range(k)]) for subset in k_subsets(n, k)
    }
    approx = maximal_minors_mp(C, digits)
    with working_precision(working_digits(digits)):
        return {subset: abs(approx[subset] - _mp_value(value)) for subset, value in exact.items()}


def digits_of_agreement(a: Any, b: Any) -> float:
    """Number of leading decimal digits on which ``a`` and ``b`` agree (``inf`` when they are equal).

    Examples
    --------
    >>> digits_of_agreement(1.0, 1.0)
    inf
    >>> round(digits_of_agreement(1.0, 1.000001), 3)
    6.0
    """
    with working_precision(60):
        x, y = _mp_value(a), _mp_value(b)
        difference = abs(x - y)
        if difference == 0:
            return math.inf
        scale = max(abs(x), abs(y))
        if scale == 0:
            return 0.0
        return float(-mpmath.log10(difference / scale))
