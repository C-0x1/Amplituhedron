r"""Symmetries of the Grassmannian that are compatible with positivity.

The twisted cyclic shift and the reflection preserve the totally non-negative Grassmannian;
the torus of positive column rescalings does as well.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from amplituhedron.core.exact_linalg import matmul
from amplituhedron.core.types import ExactMatrix, to_exact, to_fraction

__all__ = [
    "column_permutation",
    "cyclic_shift",
    "cyclic_shift_power",
    "gl_action",
    "reflection",
    "torus_action",
]
__features__ = ("R03",)


def gl_action(G: Any, C: Any) -> ExactMatrix:
    """The matrix ``G C`` (same point of the Grassmannian when ``G`` is invertible)."""
    return matmul(G, C)


def torus_action(t: Sequence[Any], C: Any) -> ExactMatrix:
    """Multiply column ``j`` by ``t[j-1]``."""
    scale = [to_fraction(x) for x in t]
    return [[x * s for x, s in zip(row, scale)] for row in to_exact(C)]


def cyclic_shift(C: Any) -> ExactMatrix:
    r"""Twisted cyclic shift: columns :math:`(c_2, \dots, c_n, (-1)^{k-1} c_1)`.

    Examples
    --------
    >>> cyclic_shift([[1, 2, 3]]) == [[2, 3, 1]]
    True
    """
    A = to_exact(C)
    sign = (-1) ** (len(A) - 1)
    return [[*row[1:], sign * row[0]] for row in A]


def cyclic_shift_power(C: Any, s: int) -> ExactMatrix:
    """Apply the twisted cyclic shift ``s`` times (``s >= 0``)."""
    A = to_exact(C)
    for _ in range(s):
        A = cyclic_shift(A)
    return A


def reflection(C: Any) -> ExactMatrix:
    r"""Reverse the column order and multiply the first row by :math:`(-1)^{k(k-1)/2}`."""
    A = [row[::-1] for row in to_exact(C)]
    k = len(A)
    if (k * (k - 1) // 2) % 2:
        A[0] = [-x for x in A[0]]
    return A


def column_permutation(C: Any, perm: Sequence[int]) -> ExactMatrix:
    """New column ``j`` is the old column ``perm[j-1]`` (1-based permutation)."""
    return [[row[p - 1] for p in perm] for row in to_exact(C)]
