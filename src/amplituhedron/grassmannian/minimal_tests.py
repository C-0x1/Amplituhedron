r"""Efficient test of total positivity with :math:`k(n-k)+1` minors.

The Pluecker coordinates of the rectangles seed form a cluster of the coordinate ring of the
Grassmannian; if they are all positive then every Pluecker coordinate is positive.
"""

from __future__ import annotations

from math import comb
from typing import Any

from amplituhedron.core.types import Subset
from amplituhedron.grassmannian.minors import minor

__all__ = ["is_totally_positive_fast", "positivity_test_set", "test_savings"]
__features__ = ("R37",)


def positivity_test_set(k: int, n: int) -> list[Subset]:
    r"""The labels :math:`[1,k]` and :math:`[1, k-i] \cup [k-i+j+1, k+j]` of the rectangles seed.

    Examples
    --------
    >>> positivity_test_set(2, 4)
    [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4)]
    """
    labels = {tuple(range(1, k + 1))}
    for i in range(1, k + 1):
        for j in range(1, n - k + 1):
            labels.add(tuple(range(1, k - i + 1)) + tuple(range(k - i + j + 1, k + j + 1)))
    return sorted(labels)


def is_totally_positive_fast(C: Any) -> bool:
    """Test total positivity with the minimal set of minors.

    The global sign is normalised by the sign of the first coordinate; a vanishing first
    coordinate gives ``False``.

    Notes
    -----
    Status: theorem (positivity of one cluster implies positivity of all Pluecker coordinates).

    References
    ----------
    [Scott2006], [FominZelevinsky2002]
    """
    k, n = len(C), len(C[0])
    labels = positivity_test_set(k, n)
    lead = minor(C, labels[0])
    if lead == 0:
        return False
    sign = 1 if lead > 0 else -1
    return all(sign * minor(C, I) > 0 for I in labels[1:])


def test_savings(k: int, n: int) -> dict[str, Any]:
    """Number of minors in the full and in the minimal test."""
    full, minimal = comb(n, k), k * (n - k) + 1
    return {"full": full, "minimal": minimal, "ratio": full / minimal}


test_savings.__test__ = False  # type: ignore[attr-defined]
