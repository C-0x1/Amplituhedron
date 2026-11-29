"""Rigorous interval enclosures, first-order propagation of uncertainties and tracked error bounds."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import mpmath

from amplituhedron.core.errors import DegeneracyError, DimensionError, ValidationError
from amplituhedron.core.types import to_exact, to_fraction

__all__ = [
    "Tracked",
    "interval_det",
    "pipeline_error",
    "propagate",
    "to_intervals",
]
__features__ = ("R35",)

MAX_EXPANSION_SIZE = 6


@contextmanager
def _interval_digits(digits: int) -> Iterator[None]:
    previous = mpmath.iv.dps
    mpmath.iv.dps = digits
    try:
        yield
    finally:
        mpmath.iv.dps = previous


def _exact_mp(x: Any) -> mpmath.mpf:
    value = to_fraction(x)
    return mpmath.mpf(value.numerator) / value.denominator


def to_intervals(M: Any, rel_err: float, digits: int = 50) -> list[list[Any]]:
    """Interval matrix whose entry ``x`` is the enclosure ``[x(1 - rel_err), x(1 + rel_err)]``.

    Examples
    --------
    >>> row = to_intervals([[2]], 0.01)[0][0]
    >>> row.a < 2 < row.b
    True
    """
    if rel_err < 0:
        raise ValidationError("the relative error must be nonnegative")
    rho = _exact_mp(rel_err)
    with _interval_digits(digits):
        out: list[list[Any]] = []
        for row in to_exact(M):
            new_row = []
            for x in row:
                centre = _exact_mp(x)
                low, high = centre * (1 - rho), centre * (1 + rho)
                new_row.append(mpmath.iv.mpf([min(low, high), max(low, high)]))
            out.append(new_row)
        return out


def _cofactor_det(M: Sequence[Sequence[Any]]) -> Any:
    n = len(M)
    if n == 1:
        return M[0][0]
    total = mpmath.iv.mpf(0)
    for j in range(n):
        minor = [list(row[:j]) + list(row[j + 1 :]) for row in M[1:]]
        term = M[0][j] * _cofactor_det(minor)
        total = total + term if j % 2 == 0 else total - term
    return total


def interval_det(M: Sequence[Sequence[Any]], digits: int = 50) -> Any:
    """Rigorous enclosure of the determinant of an interval matrix by exact cofactor expansion.

    Matrices up to size ``MAX_EXPANSION_SIZE`` are supported.

    Examples
    --------
    >>> d = interval_det([[mpmath.iv.mpf([1, 1.1])]])
    >>> bool(d.a <= 1 <= d.b)
    True
    """
    n = len(M)
    if n == 0 or any(len(row) != n for row in M):
        raise DimensionError("the interval determinant needs a nonempty square matrix")
    if n > MAX_EXPANSION_SIZE:
        raise ValidationError(f"cofactor expansion is limited to size {MAX_EXPANSION_SIZE}, got {n}")
    with _interval_digits(digits):
        entries = [[v if isinstance(v, mpmath.iv.mpf) else mpmath.iv.mpf(v) for v in row] for row in M]
        return _cofactor_det(entries)


def propagate(
    fn: Callable[..., Any], inputs: Sequence[float], uncertainties: Sequence[float]
) -> tuple[float, float]:
    """First-order propagation: the value of ``fn`` and its standard uncertainty.

    The partial derivatives are computed numerically with :func:`mpmath.diff`; the uncertainties are
    combined in quadrature assuming independent inputs.

    Examples
    --------
    >>> value, sigma = propagate(lambda x, y: x * y, [2.0, 3.0], [0.1, 0.0])
    >>> round(value, 6), round(sigma, 6)
    (6.0, 0.3)
    """
    if len(inputs) != len(uncertainties) or not inputs:
        raise ValidationError("need one uncertainty per input and at least one input")
    x = [mpmath.mpf(v) for v in inputs]
    value = fn(*x)
    variance = mpmath.mpf(0)
    for i, sigma in enumerate(uncertainties):
        if sigma == 0:
            continue

        def along(t: Any, index: int = i) -> Any:
            trial = list(x)
            trial[index] = t
            return fn(*trial)

        partial = mpmath.diff(along, x[i])
        variance += (partial * sigma) ** 2
    return float(value), float(mpmath.sqrt(variance))


@dataclass(frozen=True)
class Tracked:
    """A value with a worst-case absolute error bound that propagates through arithmetic.

    Examples
    --------
    >>> t = Tracked(1.0, 0.1) * Tracked(2.0, 0.1)
    >>> round(t.abs_err, 6)
    0.31
    """

    value: float
    abs_err: float

    def __post_init__(self) -> None:
        if self.abs_err < 0 or not math.isfinite(self.abs_err):
            raise ValidationError("the absolute error must be finite and nonnegative")

    @staticmethod
    def _coerce(other: Any) -> Tracked:
        return other if isinstance(other, Tracked) else Tracked(float(other), 0.0)

    def __add__(self, other: Any) -> Tracked:
        o = self._coerce(other)
        return Tracked(self.value + o.value, self.abs_err + o.abs_err)

    __radd__ = __add__

    def __sub__(self, other: Any) -> Tracked:
        o = self._coerce(other)
        return Tracked(self.value - o.value, self.abs_err + o.abs_err)

    def __rsub__(self, other: Any) -> Tracked:
        return self._coerce(other) - self

    def __mul__(self, other: Any) -> Tracked:
        o = self._coerce(other)
        error = abs(self.value) * o.abs_err + abs(o.value) * self.abs_err + self.abs_err * o.abs_err
        return Tracked(self.value * o.value, error)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Tracked:
        o = self._coerce(other)
        if abs(o.value) <= o.abs_err:
            raise DegeneracyError("the divisor's error bound reaches zero")
        quotient = self.value / o.value
        error = (self.abs_err + abs(quotient) * o.abs_err) / (abs(o.value) - o.abs_err)
        return Tracked(quotient, error)

    def __rtruediv__(self, other: Any) -> Tracked:
        return self._coerce(other) / self

    def __neg__(self) -> Tracked:
        return Tracked(-self.value, self.abs_err)

    def relative_error(self) -> float:
        """The error bound divided by the absolute value (``inf`` at zero)."""
        return math.inf if self.value == 0 else self.abs_err / abs(self.value)


def pipeline_error(stages: Sequence[tuple[str, Tracked]]) -> dict[str, Any]:
    """Multiply the tracked factors of named stages and report which stage dominates the error.

    Examples
    --------
    >>> report = pipeline_error([("a", Tracked(2.0, 0.2)), ("b", Tracked(3.0, 0.03))])
    >>> report["dominant_stage"], round(report["total"].value, 6)
    ('a', 6.0)
    """
    if not stages:
        raise ValidationError("the pipeline has no stages")
    total = Tracked(1.0, 0.0)
    relative: dict[str, float] = {}
    for name, factor in stages:
        total = total * factor
        relative[name] = factor.relative_error()
    dominant = max(relative, key=lambda name: relative[name])
    return {"total": total, "dominant_stage": dominant, "stage_relative_errors": relative}
