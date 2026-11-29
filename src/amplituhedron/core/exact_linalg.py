"""Exact linear algebra over the rational numbers.

All functions accept matrix-like inputs, convert them with
:func:`amplituhedron.core.types.to_exact` and never round.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.types import ExactMatrix, to_exact, to_fraction

__all__ = ["det", "det_bareiss", "identity", "inverse", "matmul", "nullspace", "rank", "rref", "solve"]
__features__ = ("R01",)


def _square(M: Any) -> ExactMatrix:
    A = to_exact(M)
    if len(A) != len(A[0]):
        raise DimensionError(f"expected a square matrix, got {len(A)} x {len(A[0])}")
    return A


def det(M: Any) -> Fraction:
    """Exact determinant by Gaussian elimination over the rationals.

    Notes
    -----
    Status: exact.  Complexity: :math:`O(n^3)` field operations.

    Examples
    --------
    >>> det([[1, 2], [3, 4]])
    Fraction(-2, 1)
    """
    A = _square(M)
    n, d = len(A), Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            if A[r][c] != 0:
                q = A[r][c] / A[c][c]
                for j in range(c, n):
                    A[r][j] -= q * A[c][j]
    return d


def det_bareiss(M: Any) -> Fraction:
    """Exact determinant of an integer matrix by fraction-free Bareiss elimination.

    Used as an independent cross-check of :func:`det`.

    Examples
    --------
    >>> det_bareiss([[2, 0], [1, 3]])
    Fraction(6, 1)
    """
    A = _square(M)
    if any(x.denominator != 1 for row in A for x in row):
        raise DimensionError("det_bareiss expects integer entries")
    B = [[int(x) for x in row] for row in A]
    n, sign, prev = len(B), 1, 1
    for c in range(n - 1):
        if B[c][c] == 0:
            p = next((r for r in range(c + 1, n) if B[r][c] != 0), None)
            if p is None:
                return Fraction(0)
            B[c], B[p] = B[p], B[c]
            sign = -sign
        for i in range(c + 1, n):
            for j in range(c + 1, n):
                B[i][j] = (B[i][j] * B[c][c] - B[i][c] * B[c][j]) // prev
        prev = B[c][c]
    return Fraction(sign * B[n - 1][n - 1])


def rref(M: Any) -> tuple[ExactMatrix, list[int]]:
    """Reduced row echelon form and the zero-based pivot columns.

    Examples
    --------
    >>> rref([[0, 1, 2], [0, 2, 5]])[1]
    [1, 2]
    """
    A = to_exact(M)
    rows, cols = len(A), len(A[0])
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        lead = A[r][c]
        A[r] = [x / lead for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                q = A[i][c]
                A[i] = [x - q * y for x, y in zip(A[i], A[r])]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return A, pivots


def rank(M: Any) -> int:
    """Exact rank.

    Examples
    --------
    >>> rank([[1, 2, 3], [2, 4, 6]])
    1
    """
    return len(rref(M)[1])


def nullspace(M: Any) -> ExactMatrix:
    """Basis of the right null space, one basis vector per row (empty list when trivial)."""
    R, pivots = rref(M)
    cols = len(R[0])
    basis: ExactMatrix = []
    for free in (c for c in range(cols) if c not in pivots):
        v = [Fraction(0)] * cols
        v[free] = Fraction(1)
        for i, p in enumerate(pivots):
            v[p] = -R[i][free]
        basis.append(v)
    return basis


def matmul(A: Any, B: Any) -> ExactMatrix:
    """Exact matrix product.

    Examples
    --------
    >>> matmul([[1, 2]], [[3], [4]])
    [[Fraction(11, 1)]]
    """
    X, Y = to_exact(A), to_exact(B)
    if len(X[0]) != len(Y):
        raise DimensionError(f"cannot multiply {len(X)} x {len(X[0])} by {len(Y)} x {len(Y[0])}")
    cols = list(zip(*Y))
    return [[sum((a * b for a, b in zip(row, col)), Fraction(0)) for col in cols] for row in X]


def identity(n: int) -> ExactMatrix:
    """Exact identity matrix of size ``n``."""
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def solve(A: Any, b: Any) -> list[Fraction]:
    """Solve ``A x = b`` for the unique solution.

    Raises
    ------
    DegeneracyError
        If the system has no solution or more than one.
    """
    X = to_exact(A)
    rhs = [to_fraction(v) for v in b]
    if len(rhs) != len(X):
        raise DimensionError("right-hand side length must equal the number of rows")
    cols = len(X[0])
    R, pivots = rref([[*row, v] for row, v in zip(X, rhs)])
    if cols in pivots or len(pivots) != cols:
        raise DegeneracyError("the linear system does not have a unique solution")
    return [R[i][cols] for i in range(cols)]


def inverse(M: Any) -> ExactMatrix:
    """Exact inverse of a square matrix.

    Raises
    ------
    DegeneracyError
        If the matrix is singular.
    """
    A = _square(M)
    n = len(A)
    R, pivots = rref([[*row, *unit] for row, unit in zip(A, identity(n))])
    if pivots != list(range(n)):
        raise DegeneracyError("matrix is singular")
    return [row[n:] for row in R]
