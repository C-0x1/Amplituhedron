"""Compatibility of cluster variables and cluster adjacency of symbols.

Two cluster variables are compatible when they occur in a common cluster.  Cluster adjacency
is the observation that letters standing next to each other in the symbol of an amplitude are
compatible.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations
from typing import Any

from amplituhedron.cluster.exploration import ExchangeGraph
from amplituhedron.cluster.gr2n import diagonals_cross

__all__ = [
    "adjacency_violations",
    "check_symbol_adjacency",
    "compatibility_table",
    "compatible",
    "gr2n_compatible",
    "hexagon_letters",
]


def compatible(v1: Any, v2: Any, graph: ExchangeGraph) -> bool:
    """Return ``True`` when two cluster variables appear in a common cluster."""
    return any(v1 in cluster and v2 in cluster for cluster in graph.clusters)


def compatibility_table(graph: ExchangeGraph) -> set[frozenset[Any]]:
    """The set of compatible pairs of distinct cluster variables."""
    return {frozenset(pair) for cluster in graph.clusters for pair in combinations(cluster, 2)}


def gr2n_compatible(d1: tuple[int, int], d2: tuple[int, int]) -> bool:
    """Compatibility in ``Gr(2, n)``: two diagonals are compatible when they do not cross."""
    return not diagonals_cross(d1, d2)


def adjacency_violations(
    word_pairs: Iterable[tuple[Any, Any]], table: set[frozenset[Any]], mutable: Iterable[Any] | None = None
) -> list[tuple[Any, Any]]:
    """The adjacent pairs of letters that are not compatible.

    Equal letters are compatible, and so is any pair involving a letter outside ``mutable``
    (a frozen variable); by default the mutable letters are those occurring in the table.

    References
    ----------
    [DrummondFosterGurdogan2018]
    """
    known = set(mutable) if mutable is not None else {v for pair in table for v in pair}
    bad = []
    for a, b in word_pairs:
        if a == b or a not in known or b not in known:
            continue
        if frozenset((a, b)) not in table:
            bad.append((a, b))
    return bad


def hexagon_letters() -> dict[str, list[tuple[int, int]]]:
    """The letters of six-particle amplitudes as coordinates ``<i j>`` of ``Gr(2, 6)``.

    The nine diagonals are the mutable letters and the six sides are frozen; ``<i j>`` is dual to
    the four-bracket of ``Gr(4, 6)`` with the complementary labels.
    """
    sides = [(i, i + 1) for i in range(1, 6)] + [(1, 6)]
    pairs = [(i, j) for i in range(1, 7) for j in range(i + 1, 7)]
    return {"mutable": [p for p in pairs if p not in sides], "frozen": sides}


def check_symbol_adjacency(
    symbol: Any, table: set[frozenset[Any]], mutable: Iterable[Any] | None = None
) -> dict[str, Any]:
    """Check cluster adjacency for every word of a symbol.

    ``symbol`` is a symbol object with a ``terms`` mapping, or an iterable of words.
    """
    words = list(symbol.terms) if hasattr(symbol, "terms") else [tuple(w) for w in symbol]
    known = None if mutable is None else list(mutable)
    violations = {}
    for word in words:
        bad = adjacency_violations(zip(word, word[1:]), table, known)
        if bad:
            violations[word] = bad
    return {"adjacent": not violations, "violations": violations, "num_words": len(words)}
