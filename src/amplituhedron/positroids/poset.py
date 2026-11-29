"""The closure poset of positroid cells."""

from __future__ import annotations

from typing import Any

import networkx as nx

from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.enumeration import enumerate_cells

__all__ = [
    "closure_poset",
    "diamond_property",
    "interval",
    "is_eulerian",
    "mobius",
    "rank_generating_polynomial",
]
__features__ = ("R14",)


def closure_poset(k: int, n: int) -> nx.DiGraph:
    """Directed graph with an edge from each cell to each of its codimension-one boundaries.

    Nodes are :class:`~amplituhedron.positroids.affine.AffinePermutation` objects with the
    attribute ``dim``.
    """
    P = nx.DiGraph()
    for f in enumerate_cells(k, n):
        P.add_node(f, dim=f.dimension())
    for f in list(P.nodes):
        for g in boundary_cells(f):
            P.add_edge(f, g)
    return P


def interval(P: nx.DiGraph, top: AffinePermutation, bottom: AffinePermutation) -> set[AffinePermutation]:
    """All cells between ``bottom`` and ``top`` in the closure order (empty if not comparable)."""
    below = nx.descendants(P, top) | {top}
    above = nx.ancestors(P, bottom) | {bottom}
    return below & above


def mobius(P: nx.DiGraph, top: AffinePermutation, bottom: AffinePermutation) -> int:
    """Moebius function of the interval from ``top`` down to ``bottom`` (0 if not comparable)."""
    cells = interval(P, top, bottom)
    if not cells:
        return 0
    order = sorted(cells, key=lambda c: -P.nodes[c]["dim"])
    below = {c: nx.descendants(P, c) for c in order}
    mu: dict[AffinePermutation, int] = {}
    for c in order:
        mu[c] = 1 if c == top else -sum(mu[z] for z in order if z in mu and c in below[z])
    return mu[bottom]


def is_eulerian(P: nx.DiGraph) -> bool:
    """Check that the Moebius function is ``(-1)^(dim difference)`` on all comparable pairs.

    References
    ----------
    [Williams2005]
    """
    for top in P.nodes:
        for bottom in nx.descendants(P, top):
            if mobius(P, top, bottom) != (-1) ** (P.nodes[top]["dim"] - P.nodes[bottom]["dim"]):
                return False
    return True


def diamond_property(P: nx.DiGraph) -> bool:
    """Every interval of length two has exactly two middle elements."""
    for top in P.nodes:
        counts: dict[Any, int] = {}
        for mid in P.successors(top):
            for bottom in P.successors(mid):
                counts[bottom] = counts.get(bottom, 0) + 1
        if any(c != 2 for c in counts.values()):
            return False
    return True


def rank_generating_polynomial(P: nx.DiGraph) -> Any:
    """The polynomial ``sum q^dim`` over all cells, as a sympy expression in ``q``."""
    import sympy

    q = sympy.Symbol("q")
    return sympy.expand(sum(q ** P.nodes[c]["dim"] for c in P.nodes))
