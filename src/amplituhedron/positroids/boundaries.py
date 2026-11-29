"""Boundaries of positroid cells: the affine Bruhat rule and matroid containment."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.oh import bases_of_cell

__all__ = ["boundaries_by_matroids", "boundary_cells", "coboundary_cells", "is_in_closure"]


def boundary_cells(f: Any) -> list[AffinePermutation]:
    r"""The codimension-one boundary cells.

    For positions :math:`i < j < i+n` with :math:`f(i) < f(j)`, no :math:`c` strictly between
    with :math:`f(i) < f(c) < f(j)`, and the swapped values still bounded, exchange the two
    values (periodically).

    References
    ----------
    [KnutsonLamSpeyer2013], [ArkaniHamedEtAl2016]

    Examples
    --------
    >>> [g.values for g in boundary_cells((2, 5, 4, 7))]
    [(1, 6, 4, 7), (2, 5, 3, 8), (2, 5, 7, 4), (5, 2, 4, 7)]
    """
    g = as_affine(f)
    n = g.n
    found = set()
    for i in range(1, n + 1):
        for j in range(i + 1, i + n):
            fi, fj = g(i), g(j)
            if (
                fi < fj
                and not any(fi < g(c) < fj for c in range(i + 1, j))
                and i <= fj <= i + n
                and j <= fi <= j + n
            ):
                values = list(g.values)
                values[i - 1] = fj
                q, r = divmod(j - 1, n)
                values[r] = fi - q * n
                found.add(AffinePermutation(tuple(values)))
    return sorted(found)


def is_in_closure(g: Any, f: Any) -> bool:
    """Return ``True`` when the cell ``g`` lies in the closure of the cell ``f``."""
    return bases_of_cell(g) <= bases_of_cell(f)


def boundaries_by_matroids(f: Any, cells: Iterable[AffinePermutation]) -> list[AffinePermutation]:
    """Independent method: cells one dimension lower whose positroid is contained in that of ``f``."""
    top = as_affine(f)
    d = top.dimension()
    return sorted(g for g in cells if g.dimension() == d - 1 and is_in_closure(g, top))


def coboundary_cells(f: Any, cells: Iterable[AffinePermutation]) -> list[AffinePermutation]:
    """Cells that have ``f`` as a codimension-one boundary."""
    target = as_affine(f)
    return sorted(g for g in cells if g.dimension() == target.dimension() + 1 and target in boundary_cells(g))
