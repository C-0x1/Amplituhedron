r"""Brackets :math:`\langle Y\, a_1 \dots a_m \rangle`.

A bracket is the determinant of the :math:`(k+m) \times (k+m)` matrix whose rows are the rows of
:math:`Y` followed by :math:`Z_{a_1}, \dots, Z_{a_m}`.  Under :math:`Y \mapsto G Y` every bracket is
multiplied by :math:`\det G`, so ratios and signs of brackets are functions on the Grassmannian.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from itertools import combinations
from typing import Any

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.types import ExactMatrix, Subset, to_exact
from amplituhedron.core.validation import check_labels

__all__ = ["all_brackets", "bracket", "bracket_symbolic", "twisted_bracket", "z_bracket"]


def _rows(Y: Any) -> ExactMatrix:
    return [] if Y is None or len(Y) == 0 else to_exact(Y)


def bracket(Y: Any, Z: Any, labels: Iterable[int]) -> Fraction:
    """The bracket ``<Y a_1 ... a_m>`` for labels in ``1..n`` given in any order.

    Examples
    --------
    >>> Z = [[1, t, t**2] for t in range(4)]
    >>> bracket([[1, 1, 2]], Z, (1, 2)), bracket([[1, 1, 2]], Z, (2, 1))
    (Fraction(1, 1), Fraction(-1, 1))
    """
    A, B = _rows(Y), to_exact(Z)
    labs = check_labels(labels, len(B))
    if len(A) + len(labs) != len(B[0]) or (A and len(A[0]) != len(B[0])):
        raise DimensionError(f"{len(A)} row(s) of Y and {len(labs)} label(s) do not fill {len(B[0])} columns")
    return det(A + [B[a - 1] for a in labs])


def z_bracket(Z: Any, labels: Iterable[int]) -> Fraction:
    """The bracket ``<a_1 ... a_{k+m}>`` of external data alone (the case ``k = 0``)."""
    return bracket([], Z, labels)


def twisted_bracket(Y: Any, Z: Any, labels: Iterable[int], k: int | None = None) -> Fraction:
    r"""A bracket with twisted cyclic labels: the label :math:`n + j` stands for :math:`(-1)^{k-1} Z_j`.

    ``k`` defaults to the number of rows of ``Y``.
    """
    B = to_exact(Z)
    n = len(B)
    kk = len(_rows(Y)) if k is None else k
    sign, reduced = 1, []
    for a in labels:
        if not isinstance(a, int) or isinstance(a, bool) or a < 1:
            raise ValidationError(f"label {a!r} is not a positive integer")
        wraps, j = divmod(a - 1, n)
        sign *= (-1) ** ((kk - 1) * wraps)
        reduced.append(j + 1)
    return sign * bracket(Y, B, reduced)


def all_brackets(Y: Any, Z: Any, m: int | None = None) -> dict[Subset, Fraction]:
    """All brackets with sorted labels, keyed by the label subset."""
    A, B = _rows(Y), to_exact(Z)
    size = len(B[0]) - len(A)
    if m is not None and m != size:
        raise DimensionError(f"m = {m} does not match {len(B[0])} columns and k = {len(A)}")
    return {I: det(A + [B[a - 1] for a in I]) for I in combinations(range(1, len(B) + 1), size)}


def bracket_symbolic(Y: Any, Z: Any, labels: Iterable[int]) -> Any:
    """The bracket as a sympy expression; ``Y`` and ``Z`` may contain symbols."""
    import sympy

    def rows(M: Any) -> list[list[Any]]:
        if M is None or len(M) == 0:
            return []
        data = M.tolist() if hasattr(M, "tolist") else M
        return [[sympy.sympify(x) for x in row] for row in data]

    ZZ = rows(Z)
    matrix = sympy.Matrix(rows(Y) + [ZZ[a - 1] for a in labels])
    if matrix.rows != matrix.cols:
        raise DimensionError("the rows of Y and the labels do not form a square matrix")
    return sympy.factor(matrix.det())
