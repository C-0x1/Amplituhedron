r"""From matrices to positroid cells.

The bounded affine permutation of a matrix with columns :math:`c_1, \dots, c_n` (indices
cyclic) is :math:`f(a) = \min\{ b \ge a : c_a \in \mathrm{span}(c_{a+1}, \dots, c_b) \}`.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.core.errors import PositivityError
from amplituhedron.core.exact_linalg import rank
from amplituhedron.grassmannian.matrices import as_point
from amplituhedron.grassmannian.positivity import is_totally_nonnegative
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.matroid import bases_from_matrix
from amplituhedron.positroids.necklace import affine_from_necklace, necklace_from_bases

__all__ = ["affine_from_matrix", "affine_via_necklace", "cell_of", "cyclic_rank_matrix"]
__features__ = ("R09",)


def _rank_of_labels(A: list[list[Any]], labels: list[int]) -> int:
    if not labels:
        return 0
    n = len(A[0])
    return rank([[row[(j - 1) % n] for j in labels] for row in A])


def affine_from_matrix(C: Any) -> AffinePermutation:
    """The bounded affine permutation defined by the cyclic rank conditions of ``C``.

    Notes
    -----
    Status: exact.  The definition does not require positivity.

    Examples
    --------
    >>> affine_from_matrix([[1, 1, 0, 0], [0, 0, 1, 1]]).values
    (2, 5, 4, 7)
    """
    A = as_point(C)
    n = len(A[0])
    values = []
    for a in range(1, n + 1):
        value = a + n
        for b in range(a, a + n):
            if _rank_of_labels(A, list(range(a + 1, b + 1))) == _rank_of_labels(A, list(range(a, b + 1))):
                value = b
                break
        values.append(value)
    return AffinePermutation(tuple(values))


def affine_via_necklace(C: Any) -> AffinePermutation:
    """Independent route: matroid of the matrix, then its necklace, then the permutation."""
    A = as_point(C)
    return affine_from_necklace(necklace_from_bases(bases_from_matrix(A), len(A[0])))


def cell_of(C: Any) -> AffinePermutation:
    """The positroid cell containing a totally non-negative matrix.

    Raises
    ------
    PositivityError
        If the matrix is not totally non-negative.
    """
    if not is_totally_nonnegative(C):
        raise PositivityError("the matrix is not totally non-negative, so it lies in no positroid cell")
    return affine_from_matrix(C)


def cyclic_rank_matrix(C: Any) -> dict[tuple[int, int], int]:
    """Ranks of the cyclic column intervals ``a..b`` for ``1 <= a <= n`` and ``a <= b < a + n``."""
    A = as_point(C)
    n = len(A[0])
    return {
        (a, b): _rank_of_labels(A, list(range(a, b + 1))) for a in range(1, n + 1) for b in range(a, a + n)
    }
