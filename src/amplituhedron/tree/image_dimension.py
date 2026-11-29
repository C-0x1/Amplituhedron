r"""Dimensions of the images of positroid cells under the amplituhedron map.

The differential of :math:`\alpha \mapsto C(\alpha) Z` is computed exactly.  Bridge coordinates
enter the matrix :math:`C(\alpha)` with degree one each, so
:math:`\partial C / \partial \alpha_j = C(\alpha + e_j) - C(\alpha)`.  A tangent vector
:math:`\dot{Y}` of the Grassmannian at :math:`Y` is read modulo the rows of :math:`Y`, which is done by
multiplying with a basis :math:`N` of the kernel of :math:`Y`.  The rank is evaluated at random
rational points; it can only be smaller than the generic rank, and equals it with overwhelming
probability.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.exact_linalg import matmul, nullspace, rank
from amplituhedron.core.rng import make_rng, random_positive_fraction
from amplituhedron.core.types import ExactMatrix, to_exact, transpose
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.bridges import bridge_matrix
from amplituhedron.positroids.enumeration import enumerate_cells

__all__ = [
    "cell_image_dimension",
    "cells_by_image_dimension",
    "generic_fiber_dimension",
    "is_full_dimensional",
]
__features__ = ("R18",)


def _rank_at(cell: AffinePermutation, Z: ExactMatrix, alphas: list[Any]) -> int:
    C0 = bridge_matrix(cell, alphas)
    Y = matmul(C0, Z)
    N = nullspace(Y)
    if len(N) != len(Z[0]) - len(Y):
        raise DegeneracyError("Y = C Z does not have full rank; is Z positive?")
    if not alphas or not N:
        return 0
    Nt = transpose(N)
    tangent: ExactMatrix = []
    for j in range(len(alphas)):
        shifted = list(alphas)
        shifted[j] = shifted[j] + 1
        C1 = bridge_matrix(cell, shifted)
        D = [[a - b for a, b in zip(r1, r0)] for r1, r0 in zip(C1, C0)]
        tangent.append([x for row in matmul(matmul(D, Z), Nt) for x in row])
    return rank(tangent)


def cell_image_dimension(f: Any, Z: Any, m: int, seed: int = 0) -> int:
    """Dimension of the image of a cell under ``C -> C Z`` (exact rank at two seeded random points).

    Examples
    --------
    >>> Z = [[1, t, t**2, t**3] for t in range(1, 6)]
    >>> cell_image_dimension((3, 4, 5, 6, 7), Z, 2)
    4
    """
    cell = as_affine(f)
    B = to_exact(Z)
    if len(B) != cell.n or len(B[0]) != cell.k + m:
        raise DimensionError(f"Z must be {cell.n} x {cell.k + m}, got {len(B)} x {len(B[0])}")
    rng = make_rng(seed)
    count = cell.dimension()
    return max(_rank_at(cell, B, [random_positive_fraction(rng) for _ in range(count)]) for _ in range(2))


def is_full_dimensional(f: Any, Z: Any, m: int) -> bool:
    """Return ``True`` when the image of the cell has the dimension ``k m`` of the amplituhedron."""
    return cell_image_dimension(f, Z, m) == as_affine(f).k * m


def generic_fiber_dimension(f: Any, Z: Any, m: int) -> int:
    """Dimension of the cell minus the dimension of its image."""
    return as_affine(f).dimension() - cell_image_dimension(f, Z, m)


def cells_by_image_dimension(k: int, n: int, Z: Any, m: int) -> dict[int, list[AffinePermutation]]:
    """All cells of ``Gr>=0(k, n)`` grouped by the dimension of their image."""
    B = to_exact(Z)
    out: dict[int, list[AffinePermutation]] = {}
    for f in enumerate_cells(k, n):
        out.setdefault(cell_image_dimension(f, B, m), []).append(f)
    return dict(sorted(out.items()))
