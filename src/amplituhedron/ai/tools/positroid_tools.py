"""Tools for positroid cells of the totally nonnegative Grassmannian.

A cell is described by its bounded affine permutation, given as the list of window values ``f(1), ..., f(n)``.
The tools convert between matrices and cells, list the combinatorial data of a cell and count the cells.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.ai.toolkit import MatrixInput, exact_matrix, fraction_text, tool
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.dataset import cell_record
from amplituhedron.positroids.enumeration import count_cells as _count_cells
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.positroids.le_network import le_matrix, le_of_affine

__all__ = [
    "cell_boundaries",
    "cell_info",
    "cell_of_matrix",
    "count_cells",
    "matrix_of_cell",
]


@tool(status="exact")
def cell_of_matrix(matrix: MatrixInput) -> dict[str, Any]:
    """Find the positroid cell that contains a totally nonnegative k x n matrix.

    Parameters
    ----------
    matrix
        The k x n matrix as rows of integers or "p/q" strings, with k at most n.

    Returns
    -------
    dict
        The window values ``window``, the one-line notation ``one_line`` and the ``dimension`` of the cell.
    """
    cell: AffinePermutation = cell_of(exact_matrix(matrix))
    return {"window": list(cell.values), "one_line": list(cell.one_line()), "dimension": cell.dimension()}


@tool(status="exact")
def cell_info(window: list[int]) -> dict[str, Any]:
    """Describe a positroid cell: dimension, necklace, Le-diagram, bridges, boundaries and number of bases.

    Parameters
    ----------
    window
        The window values f(1), ..., f(n) of the bounded affine permutation of the cell.

    Returns
    -------
    dict
        Keys ``affine``, ``one_line``, ``loops``, ``coloops``, ``dimension``, ``necklace``, ``le_diagram``,
        ``bridges``, ``boundaries`` and ``num_bases``.
    """
    return cell_record(as_affine(window))


@tool(status="exact")
def count_cells(k: int, n: int) -> int:
    """Count the positroid cells of the totally nonnegative Grassmannian Gr(k, n).

    Parameters
    ----------
    k
        The rank, with 0 < k < n.
    n
        The number of columns.

    Returns
    -------
    int
        The number of cells, which is the sum of the f-vector.
    """
    return _count_cells(k, n)


@tool(status="exact")
def cell_boundaries(window: list[int]) -> list[list[int]]:
    """List the window values of the boundary cells of a positroid cell, one entry per boundary.

    Parameters
    ----------
    window
        The window values f(1), ..., f(n) of the cell.

    Returns
    -------
    list
        The window of each boundary cell (a cell of one lower dimension).
    """
    return [list(boundary.values) for boundary in boundary_cells(as_affine(window))]


@tool(status="exact")
def matrix_of_cell(window: list[int]) -> list[list[str]]:
    """Return a representative totally nonnegative matrix of a positroid cell, from its Le-diagram.

    Parameters
    ----------
    window
        The window values f(1), ..., f(n) of the cell.

    Returns
    -------
    list
        A k x n matrix whose entries are "p/q" strings; its Plücker minors give the cell.
    """
    diagram = le_of_affine(as_affine(window))
    return [[fraction_text(x) for x in row] for row in le_matrix(diagram)]
