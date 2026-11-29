"""Plabic graphs built from bridge decompositions.

The graph is stored as a rotation system: ``rot[v]`` lists the edges at ``v`` in
counter-clockwise order, and the boundary vertices ``("b", i)`` are placed clockwise on the
boundary of the disk.  Trips turn maximally left at white vertices and maximally right at black
vertices; the trip starting at boundary vertex ``i`` ends at ``f(i)`` modulo ``n``.
"""

from __future__ import annotations

import copy
from typing import Any

import networkx as nx

from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.bridges import bridge_decomposition

__all__ = ["PlabicGraph"]
__features__ = ("R16", "R12")

Vertex = Any
Dart = tuple[int, Vertex, Vertex]


class PlabicGraph:
    """A plabic graph in a disk with ``n`` boundary vertices.

    Build one with :meth:`from_affine`.  White lollipops mark coloops and black lollipops loops;
    a bridge ``(a, c)`` contributes a white vertex on leg ``a`` and a black vertex on leg ``c``.

    References
    ----------
    [Postnikov2006], [ArkaniHamedEtAl2016]

    Examples
    --------
    >>> G = PlabicGraph.from_affine((3, 4, 5, 6))
    >>> G.trip_permutation(), G.counts()["faces"]
    ((3, 4, 1, 2), 5)
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.color: dict[int, str] = {}
        self.rot: dict[Vertex, list[int]] = {("b", i): [] for i in range(1, n + 1)}
        self.ends: dict[int, list[Vertex]] = {}
        self.top: dict[int, int] = {}
        self._e = 0
        self._v = 0
        self.cycle = [self._edge(("b", i), ("b", i % n + 1)) for i in range(1, n + 1)]

    def _edge(self, u: Vertex, v: Vertex) -> int:
        self._e += 1
        self.ends[self._e] = [u, v]
        return self._e

    def _vertex(self, color: str) -> int:
        self._v += 1
        self.color[self._v] = color
        self.rot[self._v] = []
        return self._v

    @classmethod
    def from_affine(cls, f: Any) -> PlabicGraph:
        """The plabic graph of the bridge decomposition of a cell."""
        cell = as_affine(f)
        n = cell.n
        dec = bridge_decomposition(cell)
        G = cls(n)
        coloops = set(dec.base.coloops())
        for i in range(1, n + 1):
            leaf = G._vertex("w" if i in coloops else "b")
            e = G._edge(("b", i), leaf)
            G.rot[leaf] = [e]
            G.top[i] = e
            G.rot[("b", i)] = [G.cycle[i - 1], G.cycle[i - 2], e]
        for a, c in reversed(dec.bridges):
            u, v = G._vertex("w"), G._vertex("b")
            bridge = G._edge(u, v)
            for i, x in ((a, u), (c, v)):
                old = G.top[i]
                far = G.other(old, ("b", i))
                new = G._edge(("b", i), x)
                G.rot[("b", i)][2] = new
                G.top[i] = new
                if not isinstance(far, tuple) and len(G.rot[far]) == 1:
                    del G.rot[far], G.color[far], G.ends[old]
                    G.rot[x] = [bridge, new] if x == u else [new, bridge]
                else:
                    G.ends[old][G.ends[old].index(("b", i))] = x
                    G.rot[x] = [bridge, new, old] if x == u else [new, bridge, old]
        G.simplify()
        return G

    def simplify(self) -> None:
        """Remove bivalent vertices by merging their two edges (boundary-to-boundary links are kept)."""
        for x in [v for v in list(self.color) if len(self.rot[v]) == 2]:
            e1, e2 = self.rot[x]
            p, q = self.other(e1, x), self.other(e2, x)
            if (isinstance(p, tuple) and isinstance(q, tuple)) or p == q:
                continue
            self.ends[e1] = [p, q]
            self.rot[q][self.rot[q].index(e2)] = e1
            del self.ends[e2], self.rot[x], self.color[x]
            for i, t in self.top.items():
                if t == e2:
                    self.top[i] = e1

    def copy(self) -> PlabicGraph:
        """An independent copy of the graph."""
        return copy.deepcopy(self)

    def other(self, e: int, v: Vertex) -> Vertex:
        """The endpoint of edge ``e`` that is not ``v``."""
        a, b = self.ends[e]
        return b if a == v else a

    def trip(self, i: int) -> tuple[int, list[Dart]]:
        """Follow the trip from boundary vertex ``i``; return its end label and its darts."""
        v: Vertex = ("b", i)
        e = self.top[i]
        path: list[Dart] = []
        while True:
            w = self.other(e, v)
            path.append((e, v, w))
            if isinstance(w, tuple):
                return w[1], path
            r = self.rot[w]
            step = -1 if self.color[w] == "w" else 1
            v, e = w, r[(r.index(e) + step) % len(r)]

    def trip_permutation(self) -> tuple[int, ...]:
        """End labels of the trips starting at ``1, ..., n``."""
        return tuple(self.trip(i)[0] for i in range(1, self.n + 1))

    def affine(self) -> AffinePermutation:
        """The decorated trip permutation as a bounded affine permutation."""
        pi = self.trip_permutation()
        coloops = []
        for i in range(1, self.n + 1):
            leaf = self.other(self.top[i], ("b", i))
            if pi[i - 1] == i and not isinstance(leaf, tuple) and self.color[leaf] == "w":
                coloops.append(i)
        return AffinePermutation.from_one_line(pi, coloops)

    def counts(self) -> dict[str, int]:
        """Numbers of internal vertices, edges (without the boundary circle) and interior faces."""
        edges = len(self.ends) - self.n
        return {"internal_vertices": len(self.color), "edges": edges, "faces": edges - len(self.color) + 1}

    def is_reduced(self) -> bool:
        """Return ``True`` when the number of faces minus one equals the dimension of the cell."""
        return self.counts()["faces"] - 1 == self.affine().dimension()

    def to_networkx(self) -> nx.MultiGraph:
        """The underlying multigraph (without the boundary circle) with a ``color`` node attribute."""
        H = nx.MultiGraph()
        for i in range(1, self.n + 1):
            H.add_node(("b", i), color="boundary")
        for v, c in self.color.items():
            H.add_node(v, color=c)
        for e, (a, b) in self.ends.items():
            if e not in self.cycle:
                H.add_edge(a, b, key=e)
        return H
