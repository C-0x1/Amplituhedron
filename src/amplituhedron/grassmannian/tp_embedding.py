r"""Embedding of :math:`k \times (n-k)` matrices into the Grassmannian that matches minors.

The matrix :math:`[\,\mathrm{Id}_k \mid B\,]` with :math:`B_{ij} = (-1)^{k-1-i} A_{k-1-i,\,j}`
(0-based) has the property that every minor of :math:`A` equals a Pluecker coordinate, so totally
positive matrices give totally positive points.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.types import ExactMatrix, Subset, to_exact
from amplituhedron.grassmannian.coordinates import chart_coordinates

__all__ = ["chart_matrix", "embed", "minor_correspondence"]
__features__ = ("R04",)


def embed(A: Any) -> ExactMatrix:
    """The ``k x n`` matrix ``[Id | B]`` built from a ``k x (n-k)`` matrix ``A``.

    Examples
    --------
    >>> embed([[1, 2], [3, 4]]) == [[1, 0, -3, -4], [0, 1, 1, 2]]
    True
    """
    M = to_exact(A)
    k = len(M)
    return [
        [Fraction(int(i == j)) for j in range(k)] + [(-1) ** (k - 1 - i) * x for x in M[k - 1 - i]]
        for i in range(k)
    ]


def chart_matrix(C: Any) -> ExactMatrix:
    """Inverse of :func:`embed` on the chart where the first ``k`` columns are independent."""
    k = len(to_exact(C))
    B = chart_coordinates(C, tuple(range(1, k + 1)))
    return [[(-1) ** i * x for x in B[k - 1 - i]] for i in range(k)]


def minor_correspondence(rows: Sequence[int], cols: Sequence[int], k: int) -> Subset:
    r"""The subset :math:`I` with :math:`\det A[\text{rows}, \text{cols}] = p_I(\mathrm{embed}(A))`.

    Rows and columns are 1-based; :math:`I = ([k] \setminus \{k+1-r\}) \cup \{k+c\}`.

    Examples
    --------
    >>> minor_correspondence((1,), (1,), 2)
    (1, 3)
    """
    removed = {k + 1 - r for r in rows}
    return tuple(sorted([i for i in range(1, k + 1) if i not in removed] + [k + c for c in cols]))
