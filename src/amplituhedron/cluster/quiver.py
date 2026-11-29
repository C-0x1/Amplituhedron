r"""Quivers with frozen vertices and their mutation.

A quiver is stored as its skew-symmetric exchange matrix: :math:`b_{ij}` is the number of arrows
:math:`i \to j` minus the number of arrows :math:`j \to i`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import permutations
from typing import Any

import networkx as nx

from amplituhedron.core.errors import ValidationError

__all__ = ["Quiver"]


class Quiver:
    """A quiver given by a skew-symmetric integer matrix.

    Parameters
    ----------
    B
        The exchange matrix.
    frozen
        One flag per vertex; frozen vertices are never mutated (default: none).
    names
        Vertex names (default: ``1, 2, ...``).

    References
    ----------
    [FominZelevinsky2002]

    Examples
    --------
    >>> Q = Quiver.from_arrows(("a", "b"), [("a", "b")])
    >>> Q.mutate("a").arrows()
    [('b', 'a', 1)]
    """

    def __init__(
        self,
        B: Sequence[Sequence[int]],
        frozen: Sequence[bool] | None = None,
        names: Sequence[Any] | None = None,
    ) -> None:
        self.B: tuple[tuple[int, ...], ...] = tuple(tuple(int(x) for x in row) for row in B)
        n = len(self.B)
        self.frozen: tuple[bool, ...] = tuple(bool(f) for f in frozen) if frozen is not None else (False,) * n
        self.names: tuple[Any, ...] = tuple(names) if names is not None else tuple(range(1, n + 1))
        if any(len(row) != n for row in self.B) or len(self.frozen) != n or len(set(self.names)) != n:
            raise ValidationError("the matrix must be square, with one flag and one distinct name per vertex")
        if any(self.B[i][j] != -self.B[j][i] for i in range(n) for j in range(n)):
            raise ValidationError("the exchange matrix must be skew-symmetric")

    @classmethod
    def from_arrows(
        cls, names: Sequence[Any], arrows: Iterable[tuple[Any, Any]], frozen: Iterable[Any] = ()
    ) -> Quiver:
        """Build a quiver from a list of arrows ``(tail, head)``; ``frozen`` lists frozen names."""
        labels = tuple(names)
        index = {name: t for t, name in enumerate(labels)}
        B = [[0] * len(labels) for _ in labels]
        for tail, head in arrows:
            B[index[tail]][index[head]] += 1
            B[index[head]][index[tail]] -= 1
        marked = set(frozen)
        return cls(B, [name in marked for name in labels], labels)

    @property
    def size(self) -> int:
        """Number of vertices."""
        return len(self.B)

    def index(self, v: Any) -> int:
        """Position of the vertex with the given name."""
        if v not in self.names:
            raise ValidationError(f"unknown vertex {v!r}")
        return self.names.index(v)

    def mutable(self) -> list[Any]:
        """Names of the mutable vertices."""
        return [name for name, f in zip(self.names, self.frozen) if not f]

    def mutate(self, v: Any) -> Quiver:
        r"""Mutation at a mutable vertex.

        :math:`b'_{ij} = -b_{ij}` if :math:`v \in \{i, j\}`, and
        :math:`b_{ij} + (|b_{iv}| b_{vj} + b_{iv} |b_{vj}|) / 2` otherwise.
        """
        k = self.index(v)
        if self.frozen[k]:
            raise ValidationError(f"the vertex {v!r} is frozen")
        B, n = self.B, self.size
        new = [
            [
                -B[i][j] if k in (i, j) else B[i][j] + (abs(B[i][k]) * B[k][j] + B[i][k] * abs(B[k][j])) // 2
                for j in range(n)
            ]
            for i in range(n)
        ]
        return Quiver(new, self.frozen, self.names)

    def mutation_is_involution(self, v: Any) -> bool:
        """Check that mutating twice at ``v`` gives back the quiver."""
        return self.mutate(v).mutate(v) == self

    def arrows(self) -> list[tuple[Any, Any, int]]:
        """The arrows as triples ``(tail, head, multiplicity)``."""
        n = self.size
        return [
            (self.names[i], self.names[j], self.B[i][j])
            for i in range(n)
            for j in range(n)
            if self.B[i][j] > 0
        ]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Quiver):
            return NotImplemented
        return (self.B, self.frozen, self.names) == (other.B, other.frozen, other.names)

    def __hash__(self) -> int:
        return hash((self.B, self.frozen, self.names))

    def __repr__(self) -> str:
        return f"Quiver({self.size} vertices, {len(self.arrows())} arrows, {sum(self.frozen)} frozen)"

    def is_isomorphic_to(self, other: Quiver) -> bool:
        """Test isomorphism by trying all relabellings that respect frozen vertices (small quivers only)."""
        if self.size != other.size or sorted(self.frozen) != sorted(other.frozen):
            return False
        if self.size > 8:
            raise ValidationError("the brute-force isomorphism test is limited to eight vertices")
        n = self.size
        for perm in permutations(range(n)):
            if any(self.frozen[i] != other.frozen[perm[i]] for i in range(n)):
                continue
            if all(self.B[i][j] == other.B[perm[i]][perm[j]] for i in range(n) for j in range(n)):
                return True
        return False

    def to_networkx(self) -> nx.MultiDiGraph:
        """The quiver as a directed multigraph with a ``frozen`` node attribute."""
        G = nx.MultiDiGraph()
        for name, f in zip(self.names, self.frozen):
            G.add_node(name, frozen=f)
        for tail, head, count in self.arrows():
            for _ in range(count):
                G.add_edge(tail, head)
        return G
