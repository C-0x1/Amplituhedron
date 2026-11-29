r"""Affine charts of the Grassmannian and changes of coordinates.

In the chart of a :math:`k`-subset :math:`I` with :math:`p_I \neq 0`, a point has a unique
representative with the identity matrix in the columns :math:`I`; the remaining
:math:`k \times (n-k)` block gives its coordinates.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.exact_linalg import det, inverse, matmul
from amplituhedron.core.types import ExactMatrix, Subset, to_exact
from amplituhedron.core.validation import check_subset
from amplituhedron.grassmannian.matrices import as_point, pivot_set
from amplituhedron.grassmannian.minors import nonzero_minors

__all__ = [
    "available_charts",
    "chart_coordinates",
    "from_chart",
    "schubert_cell",
    "schubert_dimension",
    "to_chart",
    "transition",
]
__features__ = ("R03",)


def to_chart(C: Any, I: Any) -> ExactMatrix:
    """The representative with the identity in columns ``I``.

    Raises
    ------
    DegeneracyError
        If the minor on ``I`` vanishes.
    """
    A = as_point(C)
    labels = check_subset(I, len(A[0]), size=len(A))
    block = [[row[j - 1] for j in labels] for row in A]
    if det(block) == 0:
        raise DegeneracyError(f"the point does not lie in the chart {labels}: its minor vanishes")
    return matmul(inverse(block), A)


def chart_coordinates(C: Any, I: Any) -> ExactMatrix:
    """The ``k x (n-k)`` block of chart coordinates (columns outside ``I``, in increasing order)."""
    A = to_chart(C, I)
    inside = set(I)
    return [[row[j] for j in range(len(row)) if j + 1 not in inside] for row in A]


def from_chart(A: Any, I: Any, n: int) -> ExactMatrix:
    """Rebuild the matrix with identity in columns ``I`` from chart coordinates."""
    coords = to_exact(A)
    labels = check_subset(I, n, size=len(coords))
    others = [j for j in range(1, n + 1) if j not in labels]
    out = [[Fraction(0)] * n for _ in coords]
    for r, row in enumerate(coords):
        out[r][labels[r] - 1] = Fraction(1)
        for value, j in zip(row, others):
            out[r][j - 1] = value
    return out


def available_charts(C: Any) -> list[Subset]:
    """All subsets whose chart contains the point."""
    return nonzero_minors(as_point(C))


def transition(A: Any, I: Any, J: Any, n: int) -> ExactMatrix:
    """Convert chart-``I`` coordinates to chart-``J`` coordinates."""
    return chart_coordinates(from_chart(A, I, n), J)


def schubert_cell(C: Any) -> Subset:
    """The lexicographically minimal non-vanishing subset (the pivot set)."""
    return pivot_set(C)


def schubert_dimension(I: Any, n: int) -> int:
    r"""Dimension :math:`\sum_r (n - k - (i_r - r))` of the Schubert cell with pivots ``I``.

    Examples
    --------
    >>> schubert_dimension((1, 2), 4), schubert_dimension((1, 3), 4), schubert_dimension((3, 4), 4)
    (4, 3, 0)
    """
    labels = check_subset(I, n)
    k = len(labels)
    return sum(n - k - (i - r) for r, i in enumerate(labels, 1))
