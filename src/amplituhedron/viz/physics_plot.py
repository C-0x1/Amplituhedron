"""Drawings for twistors, cross-ratios, soft limits, the box function, quivers and triangulations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

from amplituhedron.cluster.exploration import ExchangeGraph
from amplituhedron.cluster.quiver import Quiver
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import to_float
from amplituhedron.integrals.box import phi_closed
from amplituhedron.viz._common import axes_for, result, style
from amplituhedron.viz.palette import COBALT, INK, MUTED, TEXT, VERMILION, sequential_cmap

__all__ = [
    "plot_box_function",
    "plot_cross_ratio_scan",
    "plot_exchange_graph",
    "plot_quiver",
    "plot_soft_limit",
    "plot_triangulation",
    "plot_twistor_configuration",
]


def plot_twistor_configuration(Z: Any, ax: Axes | None = None) -> Figure | Axes:
    """Momentum twistors ``Z_i`` (rows of four components) in the chart ``(z1/z0, z2/z0)``, labelled.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.physics.momentum_twistors import positive_twistors
    >>> fig = plot_twistor_configuration(positive_twistors(6))
    >>> len([t for t in fig.axes[0].texts if t.get_text().isdigit()])
    6
    """
    B = to_float(Z)
    if B.ndim != 2 or B.shape[1] != 4:
        raise ValidationError("momentum twistors are rows of four components")
    fig, axes = axes_for(ax)
    xs = B[:, 1] / B[:, 0]
    ys = B[:, 2] / B[:, 0]
    axes.scatter(xs, ys, color=INK, s=26, zorder=3)
    for index, (x, y) in enumerate(zip(xs, ys, strict=True), start=1):
        axes.annotate(str(index), (x, y), xytext=(5, 4), textcoords="offset points", color=TEXT)
    style(axes)
    return result(fig, axes, ax)


def plot_cross_ratio_scan(
    fn: Callable[[float, float], float], us: Sequence[float], vs: Sequence[float], ax: Axes | None = None
) -> Figure | Axes:
    """Heat map of a cross-ratio function ``fn(u, v)`` over a grid.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_cross_ratio_scan(lambda u, v: u * v, [0.1, 0.2], [0.3, 0.4])
    >>> fig.axes[0].images[0].get_array().shape
    (2, 2)
    """
    grid = np.array([[float(fn(u, v)) for u in us] for v in vs])
    fig, axes = axes_for(ax, size=(5.0, 4.5))
    image = axes.imshow(
        grid,
        origin="lower",
        extent=(min(us), max(us), min(vs), max(vs)),
        aspect="auto",
        cmap=sequential_cmap(),
    )
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    axes.set_xlabel("u")
    axes.set_ylabel("v")
    style(axes)
    return result(fig, axes, ax)


def plot_soft_limit(
    ratios: Sequence[float], scales: Sequence[float], ax: Axes | None = None
) -> Figure | Axes:
    """Ratio of a quantity to its leading soft behaviour against the soft scale, on logarithmic axes.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_soft_limit([1.0, 0.5, 0.25], [1.0, 0.1, 0.01])
    >>> fig.axes[0].get_xscale()
    'log'
    """
    if len(ratios) != len(scales):
        raise ValidationError("need one ratio per soft scale")
    fig, axes = axes_for(ax)
    axes.loglog(scales, ratios, marker="o", color=COBALT, markersize=4)
    axes.set_xlabel("soft scale")
    axes.set_ylabel("ratio to leading term")
    style(axes)
    return result(fig, axes, ax)


def plot_box_function(ax: Axes | None = None, resolution: int = 30) -> Figure | Axes:
    """The box function Φ(x, y) on a logarithmic grid in ``(0.05, 2]``; outside the closed form is NaN.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_box_function(resolution=4)
    >>> fig.axes[0].collections[0].get_array().shape
    (4, 4)
    """
    grid = np.logspace(np.log10(0.05), np.log10(2.0), resolution)
    values = np.array([[_box_value(x, y) for x in grid] for y in grid])
    fig, axes = axes_for(ax, size=(5.0, 4.5))
    # The grid is logarithmic, so the cells are drawn at their own coordinates rather than as an image.
    image = axes.pcolormesh(
        grid, grid, np.ma.masked_invalid(values), shading="nearest", cmap=sequential_cmap()
    )
    axes.set_xscale("log")
    axes.set_yscale("log")
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="Φ(x, y)")
    style(axes)
    return result(fig, axes, ax)


def _box_value(x: float, y: float) -> float:
    """Φ(x, y) where the closed form applies, NaN elsewhere (the form needs (1 - x - y)^2 > 4 x y)."""
    if (1.0 - x - y) ** 2 <= 4.0 * x * y:
        return float("nan")
    return float(phi_closed(x, y))


def plot_quiver(Q: Quiver, ax: Axes | None = None) -> Figure | Axes:
    """The exchange quiver on a circle: mutable vertices are circles, frozen vertices are squares.

    One marker is drawn for every vertex.  Arrows run from ``i`` to ``j`` where ``B[i][j] > 0``.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.cluster.quiver import Quiver
    >>> fig = plot_quiver(Quiver([[0, 1], [-1, 0]]))
    >>> sum(len(c.get_offsets()) for c in fig.axes[0].collections)
    2
    """
    n = len(Q.B)
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    points = np.column_stack([np.cos(angles), np.sin(angles)])
    fig, axes = axes_for(ax, size=(4.5, 4.5))
    for i in range(n):
        for j in range(n):
            if Q.B[i][j] > 0:
                axes.annotate(
                    "",
                    xy=points[j],
                    xytext=points[i],
                    arrowprops={"arrowstyle": "-|>", "color": MUTED, "shrinkA": 10, "shrinkB": 10},
                )
    mutable = [i for i in range(n) if not Q.frozen[i]]
    frozen = [i for i in range(n) if Q.frozen[i]]
    if mutable:
        axes.scatter(points[mutable, 0], points[mutable, 1], s=280, color=COBALT, zorder=3, marker="o")
    if frozen:
        axes.scatter(points[frozen, 0], points[frozen, 1], s=280, color=VERMILION, zorder=3, marker="s")
    for i in range(n):
        axes.text(points[i, 0], points[i, 1], str(Q.names[i]), ha="center", va="center", color="white")
    axes.set_xlim(-1.4, 1.4)
    axes.set_ylim(-1.4, 1.4)
    axes.set_aspect("equal")
    axes.axis("off")
    return result(fig, axes, ax)


def plot_exchange_graph(G: ExchangeGraph, ax: Axes | None = None) -> Figure | Axes:
    """The exchange graph of a cluster algebra: one node per cluster, one edge per mutation.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.cluster.exploration import explore
    >>> from amplituhedron.cluster.rectangles import rectangles_seed_symbolic
    >>> fig = plot_exchange_graph(explore(rectangles_seed_symbolic(2, 4)))
    >>> len(fig.axes[0].collections) >= 1
    True
    """
    graph: nx.Graph = G.graph
    positions = nx.spring_layout(graph, seed=0)
    fig, axes = axes_for(ax, size=(5.5, 5.5))
    nx.draw_networkx_edges(graph, positions, ax=axes, edge_color=MUTED, width=0.8)
    nx.draw_networkx_nodes(graph, positions, ax=axes, node_color=COBALT, node_size=40)
    axes.set_title(f"{G.num_clusters} clusters")
    axes.axis("off")
    return result(fig, axes, ax)


def plot_triangulation(T: Sequence[Sequence[int]], n: int, ax: Axes | None = None) -> Figure | Axes:
    """A triangulation of the ``n``-gon: each triangle filled lightly, with its edges outlined.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_triangulation([(1, 2, 3), (1, 3, 4), (1, 4, 5)], 5)
    >>> len(fig.axes[0].patches)
    3
    """
    if n < 3:
        raise ValidationError("a polygon needs at least three vertices")
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    points = np.column_stack([np.cos(angles), np.sin(angles)])
    fig, axes = axes_for(ax, size=(4.5, 4.5))
    for triangle in T:
        corners = points[[label - 1 for label in triangle]]
        axes.add_patch(
            Polygon(corners, closed=True, facecolor=COBALT, alpha=0.12, edgecolor=INK, linewidth=1.0)
        )
    axes.scatter(points[:, 0], points[:, 1], color=INK, s=24, zorder=3)
    for index, (x, y) in enumerate(points, start=1):
        axes.text(1.12 * x, 1.12 * y, str(index), ha="center", va="center", color=TEXT)
    axes.set_xlim(-1.3, 1.3)
    axes.set_ylim(-1.3, 1.3)
    axes.set_aspect("equal")
    axes.axis("off")
    return result(fig, axes, ax)
