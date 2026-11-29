"""Exact number conversion and the basic matrix types.

Core mathematics is carried out with :class:`fractions.Fraction`.  Floating-point inputs are
converted to the exact rational number they store, so no rounding is ever introduced silently.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from amplituhedron.core.errors import DimensionError, ValidationError

__all__ = [
    "ExactMatrix",
    "Subset",
    "is_exact_input",
    "shape",
    "to_exact",
    "to_float",
    "to_fraction",
    "transpose",
]
__features__ = ("R01",)

Subset = tuple[int, ...]
ExactMatrix = list[list[Fraction]]


def to_fraction(x: Any) -> Fraction:
    """Convert a number to an exact fraction.

    Parameters
    ----------
    x
        An ``int``, ``Fraction``, string such as ``"3/7"``, ``float`` (converted to the exact binary
        value it stores), numpy scalar or sympy rational.

    Returns
    -------
    Fraction
        The exact value.

    Raises
    ------
    ValidationError
        For NaN, infinities, complex numbers and anything that is not a rational number.

    Examples
    --------
    >>> to_fraction("3/7")
    Fraction(3, 7)
    >>> to_fraction(0.5)
    Fraction(1, 2)
    """
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool | int | np.integer):
        return Fraction(int(x))
    if isinstance(x, float | np.floating):
        value = float(x)
        if math.isnan(value) or math.isinf(value):
            raise ValidationError(f"cannot convert {value!r} to an exact number")
        return Fraction(value)
    if isinstance(x, str):
        try:
            return Fraction(x.strip())
        except (ValueError, ZeroDivisionError) as exc:
            raise ValidationError(f"cannot parse {x!r} as a rational number") from exc
    if getattr(x, "is_Rational", False):
        return Fraction(int(x.p), int(x.q))
    raise ValidationError(f"cannot convert {type(x).__name__} value {x!r} to an exact number")


def _rows(M: Any) -> list[list[Any]]:
    if isinstance(M, np.ndarray):
        if M.ndim != 2:
            raise DimensionError(f"expected a 2-dimensional array, got {M.ndim} dimension(s)")
        return [list(row) for row in M]
    if hasattr(M, "tolist") and hasattr(M, "shape"):
        return [list(row) for row in M.tolist()]
    if not isinstance(M, Sequence) or isinstance(M, str):
        raise DimensionError("expected a matrix given as a sequence of rows")
    rows = []
    for row in M:
        if not isinstance(row, Sequence | np.ndarray) or isinstance(row, str):
            raise DimensionError("every row of a matrix must be a sequence")
        rows.append(list(row))
    return rows


def to_exact(M: Any) -> ExactMatrix:
    """Convert a matrix-like object to a list of rows of fractions.

    Parameters
    ----------
    M
        Nested sequences, a 2-dimensional numpy array or a sympy matrix.

    Returns
    -------
    list of list of Fraction
        A fresh exact matrix.

    Raises
    ------
    DimensionError
        If the input is empty or ragged.

    Examples
    --------
    >>> to_exact([[1, "1/2"]])
    [[Fraction(1, 1), Fraction(1, 2)]]
    """
    rows = _rows(M)
    if not rows or not rows[0]:
        raise DimensionError("a matrix needs at least one row and one column")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise DimensionError("all rows of a matrix must have the same length")
    return [[to_fraction(x) for x in row] for row in rows]


def shape(M: Any) -> tuple[int, int]:
    """Return ``(rows, columns)`` of a matrix-like object.

    Examples
    --------
    >>> shape([[1, 2, 3], [4, 5, 6]])
    (2, 3)
    """
    rows = _rows(M)
    if not rows:
        raise DimensionError("a matrix needs at least one row")
    return len(rows), len(rows[0])


def transpose(M: Any) -> ExactMatrix:
    """Return the exact transpose of a matrix.

    Examples
    --------
    >>> transpose([[1, 2], [3, 4]])[0]
    [Fraction(1, 1), Fraction(3, 1)]
    """
    exact = to_exact(M)
    return [list(col) for col in zip(*exact)]


def to_float(M: Any) -> np.ndarray:
    """Return a ``float64`` array holding the nearest floating-point values of an exact matrix."""
    return np.array([[float(x) for x in row] for row in to_exact(M)], dtype=float)


def is_exact_input(M: Any) -> bool:
    """Return ``True`` when no entry of the matrix is a floating-point number.

    Examples
    --------
    >>> is_exact_input([[1, "1/3"]]), is_exact_input([[0.5]])
    (True, False)
    """
    return not any(isinstance(x, float | np.floating) for row in _rows(M) for x in row)
