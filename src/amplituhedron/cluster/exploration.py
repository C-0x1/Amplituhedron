"""Breadth-first exploration of exchange graphs.

Clusters are identified by the exact values of their mutable variables at a generic point, so
the starting seed must be evaluated on a generic matrix; random bridge coordinates spread over
many scales are used for this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from amplituhedron.cluster.rectangles import rectangles_seed
from amplituhedron.cluster.seed import Seed
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import to_exact
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.sampling import sample_positive

__all__ = ["ExchangeGraph", "cluster_count", "expected_counts", "explore", "is_finite_type"]


@dataclass
class ExchangeGraph:
    """The result of exploring all seeds reachable by mutation.

    Parameters
    ----------
    clusters
        The clusters found, each a frozenset of values of mutable variables.
    variables
        All cluster variables found (their values).
    graph
        The exchange graph; node ``t`` is ``clusters[t]`` and edges are mutations.
    complete
        ``False`` when the search stopped at the limit.
    """

    clusters: list[frozenset[Any]]
    variables: set[Any]
    graph: nx.Graph = field(repr=False)
    complete: bool = True

    @property
    def num_clusters(self) -> int:
        """Number of clusters found."""
        return len(self.clusters)

    def non_plucker_variables(self, C: Any) -> set[Any]:
        """The cluster variables whose value is not a Plücker coordinate of ``C``."""
        return self.variables - set(maximal_minors(to_exact(C)).values())


def explore(seed: Seed, limit: int = 100000) -> ExchangeGraph:
    """Explore the exchange graph of a seed with exact numerical variables.

    References
    ----------
    [FominZelevinsky2002], [Scott2006]
    """
    mutable = seed.quiver.mutable()
    index: dict[frozenset[Any], int] = {frozenset(seed.cluster()): 0}
    clusters = [frozenset(seed.cluster())]
    variables = set(seed.cluster())
    graph = nx.Graph()
    graph.add_node(0)
    queue = [seed]
    complete = True
    while queue:
        current = queue.pop()
        here = index[frozenset(current.cluster())]
        for v in mutable:
            neighbour = current.mutate(v)
            key = frozenset(neighbour.cluster())
            if key not in index:
                if len(clusters) >= limit:
                    complete = False
                    continue
                index[key] = len(clusters)
                clusters.append(key)
                variables |= key
                queue.append(neighbour)
            graph.add_edge(here, index[key])
    return ExchangeGraph(clusters, variables, graph, complete)


def is_finite_type(k: int, n: int) -> bool:
    """Return ``True`` when the cluster algebra of ``Gr(k, n)`` has finitely many clusters.

    This is the case exactly when ``(k - 2)(n - k - 2) < 4``.

    References
    ----------
    [Scott2006]
    """
    if not 2 <= k <= n - 2:
        raise ValidationError(f"need 2 <= k <= n - 2, got k={k}, n={n}")
    return (k - 2) * (n - k - 2) < 4


def cluster_count(k: int, n: int, seed: int = 0, limit: int = 100000) -> int:
    """Number of clusters of ``Gr(k, n)`` found by exploration from the rectangles seed."""
    if not is_finite_type(k, n):
        raise ValidationError(f"Gr({k}, {n}) has infinitely many clusters")
    C = sample_positive(k, n, "wide", seed).matrix
    return explore(rectangles_seed(C), limit).num_clusters


def expected_counts() -> dict[tuple[int, int], int]:
    """Known numbers of clusters of ``Gr(k, n)`` in finite type."""
    return {(2, 4): 2, (2, 5): 5, (2, 6): 14, (2, 7): 42, (2, 8): 132, (3, 6): 50, (3, 7): 833, (3, 8): 25080}
