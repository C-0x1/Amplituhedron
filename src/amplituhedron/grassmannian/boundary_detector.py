"""Detect when positive configurations approach boundary strata.

Minors are compared after dividing by the largest absolute minor, so every quantity here is
invariant under rescaling of the matrix.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.types import Subset, to_fraction
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.positivity import classify

__all__ = [
    "boundary_distance",
    "limiting_vanishing_set",
    "near_zero_minors",
    "scaled_minors",
    "stratum_signature",
    "track_path",
]
__features__ = ("R06",)

DEFAULT_THRESHOLD = Fraction(1, 1000)


def scaled_minors(C: Any) -> dict[Subset, Fraction]:
    """Maximal minors divided by the largest absolute minor.

    Examples
    --------
    >>> scaled_minors([[1, 1, 0], [0, 2, 4]])[(1, 2)]
    Fraction(1, 2)
    """
    minors = maximal_minors(C)
    top = max(abs(v) for v in minors.values())
    return {I: v / top for I, v in minors.items()}


def near_zero_minors(C: Any, threshold: Any = DEFAULT_THRESHOLD) -> list[Subset]:
    """Subsets whose scaled minor is non-zero but smaller in absolute value than ``threshold``."""
    limit = to_fraction(threshold)
    return [I for I, v in scaled_minors(C).items() if 0 < abs(v) < limit]


def boundary_distance(C: Any) -> Fraction:
    """The smallest non-zero absolute scaled minor.

    It measures how close the point is to the next boundary stratum: it tends to zero exactly
    when a further minor is about to vanish.
    """
    return min(abs(v) for v in scaled_minors(C).values() if v != 0)


def stratum_signature(C: Any) -> frozenset[Subset]:
    """The set of non-vanishing minors, which identifies the stratum of the point."""
    return frozenset(I for I, v in maximal_minors(C).items() if v != 0)


def track_path(path: Sequence[Any], threshold: Any = DEFAULT_THRESHOLD) -> list[dict[str, Any]]:
    """Per-step diagnostics along a sequence of matrices."""
    out = []
    for step, C in enumerate(path):
        out.append(
            {
                "step": step,
                "classification": classify(C).value,
                "boundary_distance": boundary_distance(C),
                "vanishing": sorted(I for I, v in maximal_minors(C).items() if v == 0),
                "near_zero": near_zero_minors(C, threshold),
            }
        )
    return out


def limiting_vanishing_set(
    family: Callable[[Fraction], Any], ts: Sequence[Any], threshold: Any = DEFAULT_THRESHOLD
) -> list[Subset]:
    """Subsets whose scaled minor tends to zero along a one-parameter family.

    A subset is reported when the absolute scaled minor decreases strictly along ``ts`` and is
    below ``threshold`` (but not identically zero) at the last parameter value.
    """
    limit = to_fraction(threshold)
    rows = [scaled_minors(family(to_fraction(t))) for t in ts]
    out = []
    for I in rows[0]:
        values = [abs(r[I]) for r in rows]
        if all(a > b for a, b in zip(values, values[1:])) and 0 < values[-1] < limit:
            out.append(I)
    return out
