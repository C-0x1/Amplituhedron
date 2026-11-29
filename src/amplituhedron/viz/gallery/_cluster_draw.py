"""Private helpers for the integral and cluster figures: polygon glyphs, a planar layout, grids of values."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import mpmath
import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon

from amplituhedron.cluster.gr2n import associahedron_graph
from amplituhedron.integrals.box import phi_closed
from amplituhedron.integrals.polylog import five_term_residual
from amplituhedron.viz.palette import COBALT, INK, TEXT

__all__: list[str] = []

Point = tuple[float, float]
OUTWARD = 1.8  # how strongly inner vertices of the planar layout are pulled towards the outer face


def corners(n: int) -> np.ndarray:
    """The vertices ``1, ..., n`` of a regular polygon, clockwise from the top, on the unit circle."""
    angles = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(angles), np.sin(angles)])


def polygon_glyph(
    ax: Axes, centre: Point, radius: float, n: int, diagonals: Iterable[tuple[int, int]], labels: bool = False
) -> None:
    """A small ``n``-gon at ``centre`` with the given diagonals drawn in the accent colour."""
    points = np.array(centre) + radius * corners(n)
    ax.add_patch(Polygon(points, closed=True, facecolor="#FFFFFF", edgecolor=INK, linewidth=1.1, zorder=3))
    for a, b in sorted(diagonals):
        segment = points[[a - 1, b - 1]]
        ax.plot(segment[:, 0], segment[:, 1], color=COBALT, linewidth=1.5, zorder=4, solid_capstyle="round")
    if labels:
        for label, point in enumerate(np.array(centre) + 1.22 * radius * corners(n), start=1):
            ax.text(
                float(point[0]), float(point[1]), str(label), fontsize=8, color=TEXT, ha="center", va="center"
            )


def faces(graph: Any) -> list[list[Any]]:
    """The faces of a planar graph, the outer one included, as cycles of nodes (in a fixed order)."""
    _, embedding = nx.check_planarity(graph)
    found: list[list[Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for u, v in sorted(embedding.edges(), key=lambda edge: (sorted(edge[0]), sorted(edge[1]))):
        if (u, v) not in seen:
            found.append(embedding.traverse_face(u, v, mark_half_edges=seen))
    return found


@lru_cache(maxsize=2)
def schlegel(n: int = 6) -> tuple[Any, dict[Any, Point]]:
    """The flip graph of the ``n``-gon with a planar layout: one pentagonal face outside, the rest inside.

    Outer vertices sit on a regular pentagon; every other vertex is a weighted mean of its neighbours,
    with larger weights near the outer face so that the inner faces do not crowd the centre.
    """
    graph = associahedron_graph(n)
    outer = next(face for face in faces(graph) if len(face) == 5)
    depth = nx.multi_source_dijkstra_path_length(graph, set(outer))
    ring = corners(5)
    pos = {v: (float(ring[i, 0]), float(ring[i, 1])) for i, v in enumerate(outer)}
    free = [v for v in sorted(graph.nodes, key=sorted) if v not in pos]
    index = {v: t for t, v in enumerate(free)}
    matrix, rhs = np.zeros((len(free), len(free))), np.zeros((len(free), 2))
    for v in free:
        for u in graph[v]:
            weight = OUTWARD ** (-min(depth[u], depth[v]))
            matrix[index[v], index[v]] += weight
            if u in index:
                matrix[index[v], index[u]] -= weight
            else:
                rhs[index[v]] += weight * np.array(pos[u])
    solution = np.linalg.solve(matrix, rhs)
    for v, t in index.items():
        pos[v] = (float(solution[t, 0]), float(solution[t, 1]))
    return graph, pos


def edge_crossings(graph: Any, pos: dict[Any, Point]) -> int:
    """Number of pairs of edges without a common end that cross in the drawing."""

    def side(p: Point, q: Point, r: Point) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    edges = list(graph.edges())
    count = 0
    for t, (a, b) in enumerate(edges):
        for c, d in edges[t + 1 :]:
            if len({a, b, c, d}) == 4:
                first = side(pos[a], pos[b], pos[c]) * side(pos[a], pos[b], pos[d])
                second = side(pos[c], pos[d], pos[a]) * side(pos[c], pos[d], pos[b])
                count += first < 0 and second < 0
    return count


@lru_cache(maxsize=1)
def box_grid(resolution: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """The box function on a logarithmic grid; NaN where the closed form does not apply."""
    grid = np.logspace(np.log10(0.02), np.log10(4.0), resolution)
    values = np.full((resolution, resolution), np.nan)
    for r, y in enumerate(grid):
        for c, x in enumerate(grid):
            if (1.0 - x - y) ** 2 > 4.0 * x * y:
                values[r, c] = float(phi_closed(float(x), float(y), 16))
    return grid, values


def five_term_table(
    digits: tuple[int, ...] = (15, 20, 30, 40, 50, 60, 80, 100, 120),
) -> dict[int, list[float]]:
    """For each working precision: |residual| of the five-term identity at 25 points of the unit square."""
    nodes = [mpmath.mpf(j) / 10 for j in (1, 3, 5, 7, 9)]
    table = {}
    for d in digits:
        with mpmath.workdps(d + 5):
            table[d] = [float(abs(five_term_residual(x, y, d))) for x in nodes for y in nodes]
    return table
