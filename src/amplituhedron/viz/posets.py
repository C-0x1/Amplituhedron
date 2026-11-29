"""Drawings of closure posets of positroid cells: Hasse diagrams, f-vectors and intervals."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import networkx as nx
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.poset import interval
from amplituhedron.viz._common import axes_for, result, style
from amplituhedron.viz.palette import COBALT, MUTED, TEXT, VERMILION

__all__ = [
    "plot_f_vector",
    "plot_hasse",
    "plot_interval",
]

LABEL_LIMIT = 14


def _levels(nodes: Iterable[Any]) -> dict[int, list[Any]]:
    levels: dict[int, list[Any]] = {}
    for node in nodes:
        levels.setdefault(int(node.dimension()), []).append(node)
    for dim in levels:
        levels[dim].sort()
    return levels


def plot_hasse(
    P: nx.DiGraph, highlight: Iterable[Any] | None = None, ax: Axes | None = None
) -> Figure | Axes:
    """Hasse diagram of a closure poset: cells in rows by dimension, cover relations as lines.

    Small posets label each cell with its window ``f(1) ... f(n)``.  Highlighted cells are drawn in
    vermilion.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.positroids.poset import closure_poset
    >>> fig = plot_hasse(closure_poset(2, 4))
    >>> len(fig.axes[0].collections)
    1
    """
    marked = set(highlight or [])
    levels = _levels(P.nodes)
    fig, axes = axes_for(ax, size=(7.0, 5.0))
    position: dict[Any, tuple[float, float]] = {}
    for dim, nodes in levels.items():
        count = len(nodes)
        for index, node in enumerate(nodes):
            position[node] = (index - (count - 1) / 2, float(dim))
    for u, v in P.edges:
        (x0, y0), (x1, y1) = position[u], position[v]
        axes.plot([x0, x1], [y0, y1], color=MUTED, linewidth=0.8, zorder=1)
    xs = [position[node][0] for node in P.nodes]
    ys = [position[node][1] for node in P.nodes]
    colours = [VERMILION if node in marked else COBALT for node in P.nodes]
    axes.scatter(xs, ys, s=40, c=colours, zorder=2)
    if len(P.nodes) <= LABEL_LIMIT:
        for node in P.nodes:
            x, y = position[node]
            axes.text(x + 0.12, y + 0.05, " ".join(str(v) for v in node.values), fontsize=7, color=TEXT)
    axes.set_yticks(sorted(levels), labels=[f"dim {d}" for d in sorted(levels)])
    axes.set_xticks([])
    style(axes)
    axes.grid(False)
    return result(fig, axes, ax)


def plot_f_vector(fvec: Sequence[int], ax: Axes | None = None) -> Figure | Axes:
    """Bars of the number of cells in each dimension, labelled with their counts.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_f_vector([6, 12, 10, 4, 1])
    >>> len(fig.axes[0].texts)
    5
    """
    if not fvec:
        raise ValidationError("the f-vector is empty")
    fig, axes = axes_for(ax)
    bars = axes.bar(range(len(fvec)), list(fvec), width=0.4, color=COBALT)
    for bar, count in zip(bars, fvec, strict=True):
        axes.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count), ha="center", va="bottom")
    axes.set_xticks(range(len(fvec)), labels=[str(d) for d in range(len(fvec))])
    axes.set_xlabel("dimension")
    axes.set_ylabel("number of cells")
    style(axes)
    return result(fig, axes, ax)


def plot_interval(P: nx.DiGraph, top: Any, bottom: Any, ax: Axes | None = None) -> Figure | Axes:
    """Hasse diagram of the interval ``[bottom, top]`` of a closure poset, with its endpoints highlighted.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.positroids.poset import closure_poset
    >>> from amplituhedron.positroids.affine import as_affine
    >>> P = closure_poset(2, 4)
    >>> top = max(P.nodes, key=lambda f: f.dimension())
    >>> fig = plot_interval(P, top, top)
    >>> len(fig.axes[0].collections) >= 1
    True
    """
    nodes = interval(P, top, bottom)
    if top not in nodes:
        raise ValidationError("the top cell is not above the bottom cell")
    sub = P.subgraph(nodes).copy()
    return plot_hasse(sub, highlight=[top, bottom], ax=ax)
