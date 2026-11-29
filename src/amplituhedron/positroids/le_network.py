"""Boundary-measurement matrices of Le-diagram networks.

Paths in the network of a Le-diagram start at a row (source), move west along rows and south
along columns through the boxes containing 1, and leave at the bottom of a column (sink).  The
weighted path sums, with Postnikov's signs, form a matrix whose maximal minors are non-negative.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from functools import cache
from typing import Any

from amplituhedron.core.types import ExactMatrix
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.from_matrix import affine_from_matrix
from amplituhedron.positroids.le_diagram import LeDiagram, enumerate_le_diagrams

__all__ = ["affine_of_le", "le_boxes", "le_matrix", "le_matrix_generic", "le_matrix_symbolic", "le_of_affine"]
__features__ = ("R04", "R09")


def le_boxes(diagram: LeDiagram) -> list[tuple[int, int]]:
    """The 1-based ``(row, column)`` positions of the boxes containing 1, row by row."""
    return [(i + 1, j + 1) for i, row in enumerate(diagram.fill) for j, v in enumerate(row) if v]


def le_matrix_generic(diagram: LeDiagram, w: Mapping[tuple[int, int], Any]) -> list[list[Any]]:
    """Boundary-measurement matrix for weights of any ring (numbers or sympy symbols)."""
    fill, k, n = diagram.fill, diagram.k, diagram.n
    shape = diagram.shape
    row_label, col_label = diagram.row_labels, diagram.column_labels
    memo: dict[tuple[int, int], dict[int, Any]] = {}

    def paths(i: int, j: int) -> dict[int, Any]:
        if (i, j) in memo:
            return memo[(i, j)]
        acc: dict[int, Any] = {}
        west = next((b for b in range(j - 1, -1, -1) if fill[i][b]), None)
        if west is not None:
            for sink, v in paths(i, west).items():
                acc[sink] = acc.get(sink, 0) + w[(i + 1, west + 1)] * v
        south = next((a for a in range(i + 1, k) if j < shape[a] and fill[a][j]), None)
        if south is not None:
            for sink, v in paths(south, j).items():
                acc[sink] = acc.get(sink, 0) + v
        else:
            acc[col_label[j + 1]] = acc.get(col_label[j + 1], 0) + 1
        memo[(i, j)] = acc
        return acc

    A: list[list[Any]] = [[0] * n for _ in range(k)]
    for i in range(k):
        A[i][row_label[i] - 1] = 1
        start = next((b for b in range(shape[i] - 1, -1, -1) if fill[i][b]), None)
        if start is None:
            continue
        for sink, v in paths(i, start).items():
            lo, hi = sorted((row_label[i], sink))
            between = sum(1 for r in row_label if lo < r < hi)
            A[i][sink - 1] = (-1) ** between * w[(i + 1, start + 1)] * v
    return A


def le_matrix(diagram: LeDiagram, weights: Mapping[tuple[int, int], Any] | None = None) -> ExactMatrix:
    """The boundary-measurement matrix for positive weights on the boxes containing 1.

    Parameters
    ----------
    diagram
        The Le-diagram.
    weights
        Map from 1-based ``(row, column)`` to a positive number; all weights are 1 by default.

    Examples
    --------
    >>> M = le_matrix(LeDiagram(((1, 1), (1, 1)), 4))
    >>> [int(M[0][0]), int(M[1][1])]
    [1, 1]
    """
    w = {box: Fraction(1) for box in le_boxes(diagram)}
    if weights is not None:
        w.update({box: Fraction(v) for box, v in weights.items()})
    return [[Fraction(x) for x in row] for row in le_matrix_generic(diagram, w)]


def le_matrix_symbolic(diagram: LeDiagram) -> Any:
    """The boundary-measurement matrix as a sympy matrix in symbols ``w_i_j``."""
    import sympy

    w = {(i, j): sympy.Symbol(f"w_{i}_{j}", positive=True) for i, j in le_boxes(diagram)}
    return sympy.Matrix(le_matrix_generic(diagram, w))


def affine_of_le(diagram: LeDiagram) -> AffinePermutation:
    """The positroid cell of a Le-diagram."""
    return affine_from_matrix(le_matrix(diagram))


@cache
def _table(k: int, n: int) -> dict[AffinePermutation, LeDiagram]:
    return {affine_of_le(d): d for d in enumerate_le_diagrams(k, n)}


def le_of_affine(f: Any) -> LeDiagram:
    """The Le-diagram of a cell (looked up in a cached table for its ``(k, n)``)."""
    g = as_affine(f)
    return _table(g.k, g.n)[g]
