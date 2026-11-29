"""Facet brackets and the cells whose images lie on them.

Vanishing of a bracket on the image of a cell is decided by exact evaluation at two independent
random points of the cell: a bracket that is not identically zero on the cell vanishes at such
points with negligible probability.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import matmul
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.charts import CellChart
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.cyclic_polytope import gale_facets
from amplituhedron.tree.image_dimension import cell_image_dimension

__all__ = ["facet_incidence", "facet_labels", "is_boundary_cell", "vanishing_facets"]


def facet_labels(n: int, k: int, m: int) -> list[Subset]:
    """Label tuples of the brackets that vanish on the facets.

    For ``k = 1`` these are the Gale facets of the cyclic polytope; for ``m = 2`` the pairs
    ``(i, i + 1)`` and ``(n, 1)``; for ``m = 4`` the quadruples ``(i, i + 1, j, j + 1)`` and
    ``(i, i + 1, n, 1)``.
    """
    if k == 1:
        return gale_facets(n, m)
    labels: list[Subset] = []
    if m == 2:
        labels += [(i, i + 1) for i in range(1, n)]
        labels.append((n, 1))
        return labels
    if m == 4:
        labels += [(i, i + 1, j, j + 1) for i in range(1, n) for j in range(i + 2, n)]
        labels += [(i, i + 1, n, 1) for i in range(2, n - 1)]
        return labels
    raise ValidationError(f"facet brackets are known for k = 1 or m = 2, 4; got k = {k}, m = {m}")


def vanishing_facets(f: Any, Z: Any, m: int, seed: int = 0) -> list[Subset]:
    """Facet brackets that vanish on the image of the cell (exact evaluation at random points)."""
    cell = as_affine(f)
    B = to_exact(Z)
    chart = CellChart(cell)
    images = [matmul(chart.sample(seed + t), B) for t in range(2)]
    labels = facet_labels(cell.n, cell.k, m)
    return [a for a in labels if all(bracket(Y, B, a) == 0 for Y in images)]


def is_boundary_cell(f: Any, Z: Any, m: int) -> bool:
    """Return ``True`` when the image of the cell lies in the zero set of at least one facet bracket."""
    return bool(vanishing_facets(f, Z, m))


def facet_incidence(k: int, n: int, Z: Any, m: int) -> dict[Subset, list[AffinePermutation]]:
    """For every facet bracket, the cells with image dimension ``k m - 1`` on which it vanishes."""
    B = to_exact(Z)
    out: dict[Subset, list[AffinePermutation]] = {a: [] for a in facet_labels(n, k, m)}
    for f in enumerate_cells(k, n):
        if f.dimension() < k * m - 1 or cell_image_dimension(f, B, m) != k * m - 1:
            continue
        for a in vanishing_facets(f, B, m):
            out[a].append(f)
    return out
