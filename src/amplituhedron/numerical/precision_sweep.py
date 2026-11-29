"""Error versus working precision, float64 error studies and stability along degenerating families."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import Subset, shape, to_exact, to_float
from amplituhedron.numerical.precision import working_precision

__all__ = [
    "error_versus_digits",
    "float_error_study",
    "stability_curve",
    "summarize_sweep",
]


def _mp(value: Any) -> mpmath.mpf:
    if isinstance(value, Fraction):
        return mpmath.mpf(value.numerator) / value.denominator
    return mpmath.mpf(value)


def error_versus_digits(
    fn_exact: Callable[[], Any], fn_at_digits: Callable[[int], Any], digits_list: Iterable[int]
) -> list[dict[str, Any]]:
    """Error of ``fn_at_digits(d)`` against ``fn_exact()`` for each working precision ``d``.

    The exact value is computed once; each row records the absolute and relative error.

    Examples
    --------
    >>> rows = error_versus_digits(lambda: Fraction(1, 3), lambda d: mpmath.mpf(1) / 3, [10, 20])
    >>> [row["digits"] for row in rows]
    [10, 20]
    """
    digits = list(digits_list)
    if not digits:
        raise ValidationError("the sweep needs at least one precision")
    exact = fn_exact()
    rows: list[dict[str, Any]] = []
    for d in digits:
        with working_precision(int(d) + 20):
            reference = _mp(exact)
            value = _mp(fn_at_digits(int(d)))
            absolute = abs(value - reference)
            relative = absolute / abs(reference) if reference != 0 else absolute
        rows.append({"digits": int(d), "abs_error": float(absolute), "rel_error": float(relative)})
    return rows


def _maximal_minors_exact(C: Any) -> dict[Subset, Fraction]:
    rows = to_exact(C)
    k, n = shape(C)
    return {
        subset: exact_det([[rows[r][c - 1] for c in subset] for r in range(k)]) for subset in k_subsets(n, k)
    }


def _float_minors(C: Any) -> dict[Subset, float]:
    A = to_float(C)
    k, n = A.shape
    return {subset: float(np.linalg.det(A[:, [c - 1 for c in subset]])) for subset in k_subsets(n, k)}


def float_error_study(C: Any) -> dict[str, Any]:
    """Exact versus float64 maximal minors of ``C``: absolute and relative errors per minor.

    Relative errors are measured against the exact minor, or are absolute when the exact minor is zero.

    Examples
    --------
    >>> float_error_study([[1, 0, 1], [0, 1, 2]])["max_relative_error"] < 1e-12
    True
    """
    k, n = shape(C)
    if k > n or k == 0:
        raise ValidationError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    exact = _maximal_minors_exact(C)
    approx = _float_minors(C)
    per_minor: list[dict[str, Any]] = []
    for subset, value in exact.items():
        error = abs(approx[subset] - float(value))
        relative = error / abs(float(value)) if value != 0 else error
        per_minor.append(
            {
                "subset": subset,
                "exact": value,
                "float": approx[subset],
                "abs_error": error,
                "rel_error": relative,
            }
        )
    return {
        "minors": per_minor,
        "max_relative_error": max(row["rel_error"] for row in per_minor),
        "max_absolute_error": max(row["abs_error"] for row in per_minor),
    }


def stability_curve(family: Callable[[Any], Any], ts: Sequence[Any]) -> list[dict[str, Any]]:
    """Along a family of exact matrices ``family(t)``, track the smallest minor and the float64 error.

    Examples
    --------
    >>> rows = stability_curve(lambda t: [[1, 1], [1, 1 + t]], [Fraction(1, 10), Fraction(1, 1000)])
    >>> [row["smallest_minor"] for row in rows]
    [Fraction(1, 10), Fraction(1, 1000)]
    """
    rows: list[dict[str, Any]] = []
    for t in ts:
        matrix = family(t)
        study = float_error_study(matrix)
        exact_minors = [row["exact"] for row in study["minors"]]
        smallest = min(exact_minors, key=lambda v: abs(v))
        rows.append(
            {
                "t": t,
                "smallest_minor": smallest,
                "float_max_relative_error": study["max_relative_error"],
            }
        )
    return rows


def summarize_sweep(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summary of a precision sweep: extreme errors, the number of rows and whether the error decreases.

    Examples
    --------
    >>> summarize_sweep([{"digits": 10, "rel_error": 1e-5}, {"digits": 20, "rel_error": 1e-15}])["decreasing"]
    True
    """
    if not rows:
        raise ValidationError("the sweep has no rows")
    ordered = sorted(rows, key=lambda row: row["digits"])
    errors = [float(row["rel_error"]) for row in ordered]
    decreasing = all(later <= earlier for earlier, later in zip(errors, errors[1:], strict=False))
    return {
        "rows": len(rows),
        "max_error": max(errors),
        "min_error": min(errors),
        "decreasing": decreasing,
    }
