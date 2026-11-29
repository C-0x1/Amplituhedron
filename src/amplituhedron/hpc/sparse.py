"""Mod-2 boundary matrices of the positroid cell complex and their homology over GF(2)."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.enumeration import enumerate_cells

__all__ = [
    "betti_numbers_mod2",
    "boundary_matrix",
    "boundary_squared_is_zero",
    "incidence_density",
]


def _cells_by_dimension(k: int, n: int) -> dict[int, list]:
    if not (1 <= k < n):
        raise ValidationError(f"need 1 <= k < n, got k={k}, n={n}")
    groups: dict[int, list] = {}
    for cell in enumerate_cells(k, n):
        groups.setdefault(cell.dimension(), []).append(cell)
    for dim in groups:
        groups[dim].sort()
    return groups


def boundary_matrix(k: int, n: int, d: int) -> sp.csr_matrix:
    """Mod-2 incidence matrix: rows index cells of dimension ``d - 1``, columns cells of dimension ``d``.

    Entry ``(g, f)`` is 1 exactly when ``g`` is a codimension-one boundary cell of ``f``.

    Examples
    --------
    >>> boundary_matrix(2, 4, 4).shape
    (4, 1)
    """
    groups = _cells_by_dimension(k, n)
    lower = groups.get(d - 1, [])
    upper = groups.get(d, [])
    index = {cell: i for i, cell in enumerate(lower)}
    rows, cols = [], []
    for j, cell in enumerate(upper):
        for face in boundary_cells(cell):
            if face in index:
                rows.append(index[face])
                cols.append(j)
    data = np.ones(len(rows), dtype=np.uint8)
    matrix = sp.coo_matrix((data, (rows, cols)), shape=(len(lower), len(upper)), dtype=np.uint8)
    return matrix.tocsr()


def _mod2_product_is_zero(a: sp.csr_matrix, b: sp.csr_matrix) -> bool:
    product = (a.astype(np.int64) @ b.astype(np.int64)).tocsr()
    product.data = product.data % 2
    product.eliminate_zeros()
    return product.nnz == 0


def boundary_squared_is_zero(k: int, n: int) -> bool:
    """Whether every two consecutive boundary matrices multiply to zero mod 2 (the diamond property).

    Examples
    --------
    >>> boundary_squared_is_zero(2, 4)
    True
    """
    groups = _cells_by_dimension(k, n)
    top = max(groups)
    matrices = {d: boundary_matrix(k, n, d) for d in range(1, top + 1)}
    return all(_mod2_product_is_zero(matrices[d], matrices[d + 1]) for d in range(1, top))


def _rank_mod2(matrix: np.ndarray) -> int:
    M = (np.asarray(matrix, dtype=np.uint8) % 2).copy()
    rank = 0
    rows, cols = M.shape
    for col in range(cols):
        pivot = next((r for r in range(rank, rows) if M[r, col]), None)
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for r in range(rows):
            if r != rank and M[r, col]:
                M[r] ^= M[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def betti_numbers_mod2(k: int, n: int) -> list[int]:
    """Betti numbers of the positroid cell complex ``Gr_{>=0}(k, n)`` over GF(2).

    The complex is a closed ball, so the result is ``[1, 0, ..., 0]``.

    Examples
    --------
    >>> betti_numbers_mod2(2, 4)
    [1, 0, 0, 0, 0]
    """
    groups = _cells_by_dimension(k, n)
    top = max(groups)
    counts = {d: len(groups.get(d, [])) for d in range(top + 2)}
    ranks = {
        d: _rank_mod2(boundary_matrix(k, n, d).toarray()) if counts.get(d, 0) else 0 for d in range(top + 2)
    }
    ranks[0] = 0
    ranks[top + 1] = 0
    return [counts[d] - ranks[d] - ranks[d + 1] for d in range(top + 1)]


def incidence_density(k: int, n: int) -> float:
    """Fraction of nonzero entries among all entries of the boundary matrices of ``Gr_{>=0}(k, n)``.

    Examples
    --------
    >>> round(incidence_density(2, 4), 3)
    0.339
    """
    groups = _cells_by_dimension(k, n)
    top = max(groups)
    nonzero = 0
    possible = 0
    for d in range(1, top + 1):
        matrix = boundary_matrix(k, n, d)
        nonzero += int(matrix.nnz)
        possible += int(matrix.shape[0]) * int(matrix.shape[1])
    return nonzero / possible if possible else 0.0
