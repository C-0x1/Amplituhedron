"""Input validation helpers used by the engines."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from amplituhedron.core.errors import DegeneracyError, DimensionError, ValidationError
from amplituhedron.core.exact_linalg import rank
from amplituhedron.core.types import ExactMatrix, Subset, to_exact

__all__ = ["check_full_rank", "check_labels", "check_matrix", "check_positive_int", "check_subset"]


def check_matrix(M: Any, rows: int | None = None, cols: int | None = None) -> ExactMatrix:
    """Convert to an exact matrix and optionally check its shape.

    Raises
    ------
    DimensionError
        If the shape differs from the requested one.
    """
    A = to_exact(M)
    if rows is not None and len(A) != rows:
        raise DimensionError(f"expected {rows} row(s), got {len(A)}")
    if cols is not None and len(A[0]) != cols:
        raise DimensionError(f"expected {cols} column(s), got {len(A[0])}")
    return A


def check_full_rank(M: Any) -> ExactMatrix:
    """Return the exact matrix if it has full row rank.

    Raises
    ------
    DegeneracyError
        If the rank is smaller than the number of rows.
    """
    A = to_exact(M)
    if rank(A) < len(A):
        raise DegeneracyError("matrix does not have full row rank")
    return A


def check_positive_int(x: Any, name: str) -> int:
    """Return ``x`` if it is a positive integer."""
    if not isinstance(x, int) or isinstance(x, bool) or x < 1:
        raise ValidationError(f"{name} must be a positive integer, got {x!r}")
    return x


def check_labels(labels: Iterable[int], n: int) -> tuple[int, ...]:
    """Return the labels as a tuple after checking that each lies in ``1..n``."""
    out = tuple(labels)
    for label in out:
        if not isinstance(label, int) or isinstance(label, bool) or not 1 <= label <= n:
            raise ValidationError(f"label {label!r} is not an integer in 1..{n}")
    return out


def check_subset(I: Iterable[int], n: int, size: int | None = None) -> Subset:
    """Return ``I`` as a sorted tuple of distinct labels in ``1..n``.

    Examples
    --------
    >>> check_subset((3, 1), 4)
    (1, 3)
    """
    out = tuple(sorted(check_labels(I, n)))
    if len(set(out)) != len(out):
        raise ValidationError(f"subset {out} has repeated labels")
    if size is not None and len(out) != size:
        raise ValidationError(f"expected a subset of size {size}, got {len(out)}")
    return out
