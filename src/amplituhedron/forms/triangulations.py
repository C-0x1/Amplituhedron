"""Triangulations of cyclic polytopes used to assemble canonical forms."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import Subset, to_float
from amplituhedron.tree.cyclic_polytope import fan_triangulation, gale_facets

__all__ = ["bcfw_m4", "fan", "is_triangulation_of_cyclic", "polygon_fan", "triangulation_from_hull"]


def fan(n: int, m: int, ref: int = 1) -> list[Subset]:
    """The fan triangulation of ``C(n, m)`` from the vertex ``ref``."""
    return fan_triangulation(n, m, ref)


def polygon_fan(n: int, ref: int = 1) -> list[Subset]:
    """Triangles of the fan of an ``n``-gon from the vertex ``ref``.

    Examples
    --------
    >>> polygon_fan(5, 3)
    [(1, 2, 3), (1, 3, 5), (3, 4, 5)]
    """
    return fan_triangulation(n, 2, ref)


def bcfw_m4(n: int) -> list[Subset]:
    """The BCFW triangulation for ``k = 1``, ``m = 4``: the simplices ``(1, i, i+1, j, j+1)``.

    Examples
    --------
    >>> bcfw_m4(6)
    [(1, 2, 3, 4, 5), (1, 2, 3, 5, 6), (1, 3, 4, 5, 6)]
    """
    return [(1, i, i + 1, j, j + 1) for i in range(2, n - 2) for j in range(i + 2, n)]


def triangulation_from_hull(Z: Any, ref: int = 1) -> list[Subset]:
    """Fan triangulation of an arbitrary convex polytope with simplicial facets (numeric hull).

    The rows of ``Z`` are ``(1, coordinates)``; the facets are found with SciPy and joined to the
    vertex ``ref``.
    """
    from scipy.spatial import ConvexHull

    A = to_float(Z)
    if not (A[:, 0] > 0).all():
        raise ValidationError("the first column of Z must be positive")
    points = A[:, 1:] / A[:, :1]
    if not 1 <= ref <= len(points):
        raise ValidationError(f"reference vertex {ref} is not in 1..{len(points)}")
    if points.shape[1] == 1:
        order = np.argsort(points[:, 0])
        facets: set[Subset] = {(int(order[0]) + 1,), (int(order[-1]) + 1,)}
    else:
        hull = ConvexHull(points)
        facets = {tuple(sorted(int(v) + 1 for v in simplex)) for simplex in hull.simplices}
    return sorted(tuple(sorted((ref, *F))) for F in facets if ref not in F)


def is_triangulation_of_cyclic(simplices: Iterable[Sequence[int]], n: int, m: int) -> bool:
    """Combinatorial test that simplices triangulate ``C(n, m)``.

    Every ridge (an ``m``-subset of a simplex) must either be shared by exactly two simplices or
    lie in exactly one simplex and be a facet of the polytope, and every facet must occur.
    """
    cells = [tuple(sorted(s)) for s in simplices]
    if len(set(cells)) != len(cells) or any(len(set(s)) != m + 1 for s in cells):
        return False
    count: dict[Subset, int] = {}
    for s in cells:
        for ridge in combinations(s, m):
            count[ridge] = count.get(ridge, 0) + 1
    boundary = set(gale_facets(n, m))
    if any(c > 2 or (c == 1) != (ridge in boundary) for ridge, c in count.items()):
        return False
    return boundary <= set(count)
