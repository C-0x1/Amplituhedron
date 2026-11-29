r"""Ordered maximal minors of a :math:`k \times n` matrix.

The maximal minor for a :math:`k`-subset :math:`I` is the determinant of the columns labelled by
:math:`I` (1-based, increasing).  These are the Pluecker coordinates of the row space.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb
from typing import Any

from amplituhedron.core.exact_linalg import det
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import Subset, to_exact

__all__ = ["count_minors", "maximal_minors", "minor", "minor_vector", "minors_symbolic", "nonzero_minors"]
__features__ = ("C1", "R01")


def minor(C: Any, I: Any) -> Fraction:
    """The maximal minor of ``C`` on the columns ``I``.

    Examples
    --------
    >>> minor([[1, 0, -1, -2], [0, 1, 3, 4]], (2, 3))
    Fraction(1, 1)
    """
    A = to_exact(C)
    return det([[row[j - 1] for j in I] for row in A])


def maximal_minors(C: Any) -> dict[Subset, Fraction]:
    r"""All maximal minors, keyed by subset in lexicographic order.

    Notes
    -----
    Status: exact.  Complexity: :math:`\\binom{n}{k}` determinants of size :math:`k`.

    Examples
    --------
    >>> m = maximal_minors([[1, 0, -1, -2], [0, 1, 3, 4]])
    >>> [int(v) for v in m.values()]
    [1, 3, 4, 1, 2, 2]
    """
    A = to_exact(C)
    return {I: det([[row[j - 1] for j in I] for row in A]) for I in k_subsets(len(A[0]), len(A))}


def minor_vector(C: Any) -> list[Fraction]:
    """The maximal minors as a list in lexicographic order of subsets."""
    return list(maximal_minors(C).values())


def nonzero_minors(C: Any) -> list[Subset]:
    """Subsets whose maximal minor does not vanish."""
    return [I for I, v in maximal_minors(C).items() if v != 0]


def minors_symbolic(C: Any) -> dict[Subset, Any]:
    """Maximal minors of a sympy matrix as factored sympy expressions."""
    import sympy

    M = sympy.Matrix(C)
    k, n = M.shape
    return {
        I: sympy.factor(M.extract(list(range(k)), [j - 1 for j in I]).det(method="berkowitz"))
        for I in k_subsets(n, k)
    }


def count_minors(n: int, k: int) -> int:
    """Number of maximal minors of a ``k x n`` matrix.

    Examples
    --------
    >>> count_minors(6, 3)
    20
    """
    return comb(n, k)
