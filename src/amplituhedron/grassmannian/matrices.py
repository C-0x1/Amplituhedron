r"""Matrix representatives of points of the Grassmannian :math:`\mathrm{Gr}(k, n)`.

A point is the row space of a full-rank :math:`k \times n` matrix :math:`C`; two matrices
represent the same point when they differ by the left action of :math:`GL(k)`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.exact_linalg import rank, rref
from amplituhedron.core.rng import make_rng, random_fraction_matrix
from amplituhedron.core.types import ExactMatrix, Subset, to_exact
from amplituhedron.core.validation import check_subset

__all__ = [
    "as_point",
    "canonical_form",
    "columns",
    "coordinate_subspace",
    "direct_sum",
    "pivot_set",
    "random_point",
    "same_point",
]
__features__ = ("C1", "R01")


def as_point(C: Any) -> ExactMatrix:
    """Validate that ``C`` is a full-rank ``k x n`` matrix with ``k <= n`` and return it exactly.

    Raises
    ------
    DegeneracyError
        If the rows are linearly dependent.
    """
    A = to_exact(C)
    if len(A) > len(A[0]):
        raise DimensionError(f"need k <= n, got a {len(A)} x {len(A[0])} matrix")
    if rank(A) < len(A):
        raise DegeneracyError("matrix does not have full row rank, so it is not a point of the Grassmannian")
    return A


def canonical_form(C: Any) -> ExactMatrix:
    """The reduced row echelon form, a canonical representative of the point."""
    return rref(as_point(C))[0]


def pivot_set(C: Any) -> Subset:
    """The pivot columns of the echelon form as 1-based labels.

    Examples
    --------
    >>> pivot_set([[1, 0, -1, -2], [0, 1, 3, 4]])
    (1, 2)
    """
    return tuple(p + 1 for p in rref(as_point(C))[1])


def same_point(C1: Any, C2: Any) -> bool:
    """Return ``True`` when two matrices have the same row space.

    Examples
    --------
    >>> same_point([[1, 2, 3]], [[2, 4, 6]])
    True
    """
    return canonical_form(C1) == canonical_form(C2)


def random_point(k: int, n: int, rng: np.random.Generator | None = None) -> ExactMatrix:
    """A random full-rank integer matrix (reproducible for a seeded generator)."""
    generator = rng if rng is not None else make_rng()
    while True:
        M = random_fraction_matrix(generator, k, n)
        if rank(M) == k:
            return M


def coordinate_subspace(I: Any, n: int) -> ExactMatrix:
    """The matrix with unit rows ``e_i`` for ``i`` in ``I``.

    Examples
    --------
    >>> coordinate_subspace((2, 4), 4) == [[0, 1, 0, 0], [0, 0, 0, 1]]
    True
    """
    labels = check_subset(I, n)
    return to_exact([[int(j == i) for j in range(1, n + 1)] for i in labels])


def columns(C: Any, labels: Any) -> ExactMatrix:
    """The sub-matrix with the given 1-based column labels, in the given order."""
    A = to_exact(C)
    return [[row[j - 1] for j in labels] for row in A]


def direct_sum(C1: Any, C2: Any) -> ExactMatrix:
    """Block-diagonal sum of two matrices."""
    A, B = to_exact(C1), to_exact(C2)
    zero_a, zero_b = [0] * len(A[0]), [0] * len(B[0])
    return to_exact([[*row, *zero_b] for row in A] + [[*zero_a, *row] for row in B])
