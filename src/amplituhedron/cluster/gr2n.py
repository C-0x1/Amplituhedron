r"""The cluster structure of :math:`\mathrm{Gr}(2, n)`: triangulations of a polygon.

Clusters correspond to triangulations of the :math:`n`-gon, cluster variables to diagonals
(Plücker coordinates :math:`p_{ij}`), frozen variables to sides, and mutations to flips, whose
exchange relations are three-term Plücker relations.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import networkx as nx

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import to_exact
from amplituhedron.grassmannian.minors import minor

__all__ = [
    "associahedron_graph",
    "diagonals_cross",
    "flip",
    "flip_is_plucker_relation",
    "triangulation_seed",
    "triangulations",
]

Diagonal = tuple[int, int]


@cache
def _triangulate(vertices: tuple[int, ...]) -> tuple[frozenset[Diagonal], ...]:
    if len(vertices) < 4:
        return (frozenset(),)
    first, last = vertices[0], vertices[-1]
    out = []
    for t in range(1, len(vertices) - 1):
        apex = vertices[t]
        new = {
            d for d in ((first, apex), (apex, last)) if abs(vertices.index(d[0]) - vertices.index(d[1])) > 1
        }
        for left in _triangulate(vertices[: t + 1]):
            for right in _triangulate(vertices[t:]):
                out.append(frozenset(new) | left | right)
    return tuple(out)


def triangulations(n: int) -> list[frozenset[Diagonal]]:
    """All triangulations of the ``n``-gon as sets of diagonals ``(i, j)`` with ``i < j``.

    Examples
    --------
    >>> [len(triangulations(n)) for n in (4, 5, 6, 7)]
    [2, 5, 14, 42]
    """
    if n < 3:
        raise ValidationError(f"need n >= 3, got {n}")
    return sorted(_triangulate(tuple(range(1, n + 1))), key=sorted)


def diagonals_cross(d1: Diagonal, d2: Diagonal) -> bool:
    """Return ``True`` when two diagonals cross in the interior of the polygon."""
    (a, b), (c, d) = sorted(d1), sorted(d2)
    return a < c < b < d or c < a < d < b


def _quadrilateral(
    triangulation: frozenset[Diagonal], diagonal: Diagonal, n: int
) -> tuple[int, int, int, int]:
    a, c = sorted(diagonal)
    if (a, c) not in triangulation:
        raise ValidationError(f"{diagonal} is not a diagonal of the triangulation")
    edges = set(triangulation) | {(i, i + 1) for i in range(1, n)} | {(1, n)}

    def joined(u: int, v: int) -> bool:
        return (min(u, v), max(u, v)) in edges

    b = next(v for v in range(a + 1, c) if joined(a, v) and joined(v, c))
    d = next(v for v in [*range(c + 1, n + 1), *range(1, a)] if joined(a, v) and joined(v, c))
    return a, b, c, d


def flip(triangulation: frozenset[Diagonal], diagonal: Diagonal, n: int | None = None) -> frozenset[Diagonal]:
    """Replace a diagonal by the other diagonal of the quadrilateral around it."""
    size = n if n is not None else len(triangulation) + 3
    _a, b, _c, d = _quadrilateral(triangulation, diagonal, size)
    return (triangulation - {tuple(sorted(diagonal))}) | {(min(b, d), max(b, d))}  # type: ignore[arg-type]


def triangulation_seed(triangulation: frozenset[Diagonal], C: Any) -> dict[Diagonal, Any]:
    """Plücker coordinates ``p_ij`` of a ``2 x n`` matrix for the sides and the diagonals."""
    A = to_exact(C)
    n = len(A[0])
    sides = [(i, i + 1) for i in range(1, n)] + [(1, n)]
    return {d: minor(A, d) for d in [*sides, *sorted(triangulation)]}


def flip_is_plucker_relation(triangulation: frozenset[Diagonal], diagonal: Diagonal, C: Any) -> bool:
    r"""Check the exchange relation of a flip exactly.

    :math:`p_{ac} p_{bd} = p_{ab} p_{cd} + p_{ad} p_{bc}` for the quadrilateral around the diagonal.
    """
    A = to_exact(C)
    a, b, c, d = _quadrilateral(triangulation, diagonal, len(A[0]))
    a, b, c, d = sorted((a, b, c, d))

    def p(i: int, j: int) -> Any:
        return minor(A, (i, j))

    return bool(p(a, c) * p(b, d) == p(a, b) * p(c, d) + p(a, d) * p(b, c))


def associahedron_graph(n: int) -> nx.Graph:
    """The flip graph of triangulations of the ``n``-gon (the 1-skeleton of an associahedron)."""
    G = nx.Graph()
    for T in triangulations(n):
        G.add_node(T)
        for diagonal in T:
            G.add_edge(T, flip(T, diagonal, n))
    return G
