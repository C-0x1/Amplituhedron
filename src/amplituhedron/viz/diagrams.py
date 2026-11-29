"""Combinatorial drawings: Le-diagrams, chord diagrams, plabic graphs, necklaces and bridge ladders."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

from amplituhedron.positroids.bridges import bridge_decomposition
from amplituhedron.positroids.le_diagram import LeDiagram
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.viz._common import axes_for, result
from amplituhedron.viz.palette import COBALT, INK, MUTED, PAPER, TEXT, VERMILION

__all__ = [
    "plot_bridge_ladder",
    "plot_chord_diagram",
    "plot_le_diagram",
    "plot_necklace",
    "plot_plabic",
]
__features__ = ("R12",)


def plot_le_diagram(D: LeDiagram, ax: Axes | None = None) -> Figure | Axes:
    """The Le-diagram in its ``k x (n - k)`` box: filled boxes show ``1``, empty boxes show ``0``.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.positroids.le_diagram import enumerate_le_diagrams
    >>> fig = plot_le_diagram(enumerate_le_diagrams(2, 4)[0])
    >>> len(fig.axes[0].patches) > 0
    True
    """
    width = D.n - D.k
    fig, axes = axes_for(ax, size=(4.0, 4.0))
    for r, row in enumerate(D.fill):
        for c, value in enumerate(row):
            fill = COBALT if value else PAPER
            axes.add_patch(Rectangle((c, -r - 1), 1, 1, facecolor=fill, edgecolor=INK, linewidth=1.0))
            axes.text(
                c + 0.5,
                -r - 0.5,
                "+" if value else "0",
                ha="center",
                va="center",
                color=PAPER if value else MUTED,
            )
    axes.set_xlim(0, max(width, 1))
    axes.set_ylim(-max(D.k, 1), 0)
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_title(f"Le-diagram in a {D.k} × {width} box")
    return result(fig, axes, ax)


def plot_chord_diagram(f: Any, ax: Axes | None = None) -> Figure | Axes:
    """Circle with an arrow from each ``i`` to ``f(i)``; loops and coloops use different markers.

    A loop is a fixed point ``f(i) = i``; a coloop is ``f(i) = i + n``.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.positroids.affine import as_affine
    >>> fig = plot_chord_diagram(as_affine((2, 5, 4, 7)))
    >>> len(fig.axes[0].patches) >= 4
    True
    """
    values = tuple(int(v) for v in f.values)
    n = len(values)
    fig, axes = axes_for(ax, size=(4.5, 4.5))
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    points = [(np.cos(a), np.sin(a)) for a in angles]
    axes.add_patch(plt.Circle((0, 0), 1.0, fill=False, edgecolor=MUTED, linewidth=1.0))
    for i, (x, y) in enumerate(points, start=1):
        axes.text(1.2 * x, 1.2 * y, str(i), ha="center", va="center", color=TEXT)
    for i, target in enumerate(values, start=1):
        start = points[i - 1]
        if target == i:
            axes.scatter(
                [start[0]], [start[1]], marker="o", s=60, facecolors=PAPER, edgecolors=VERMILION, zorder=3
            )
            continue
        if target == i + n:
            axes.scatter([start[0]], [start[1]], marker="s", s=60, facecolors=PAPER, edgecolors=INK, zorder=3)
            continue
        end = points[(target - 1) % n]
        axes.add_patch(
            FancyArrowPatch(
                start, end, connectionstyle="arc3,rad=0.25", arrowstyle="-|>", color=COBALT, mutation_scale=10
            )
        )
    axes.set_xlim(-1.4, 1.4)
    axes.set_ylim(-1.4, 1.4)
    axes.set_aspect("equal")
    axes.axis("off")
    return result(fig, axes, ax)


def plot_plabic(G: PlabicGraph, ax: Axes | None = None) -> Figure | Axes:
    """Plabic graph: boundary points on a circle, internal vertices placed by a fixed layout.

    White vertices are drawn as open circles and black vertices as filled circles with a dark outline.
    Exactly ``n`` boundary markers are drawn.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.positroids.affine import as_affine
    >>> fig = plot_plabic(PlabicGraph.from_affine(as_affine((2, 5, 4, 7))))
    >>> len(fig.axes[0].collections[0].get_offsets())
    4
    """
    H = G.to_networkx()
    n = G.n
    boundary = [("b", i) for i in range(1, n + 1)]
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    fixed = {node: (float(np.cos(a)), float(np.sin(a))) for node, a in zip(boundary, angles, strict=True)}
    interior = [v for v in H.nodes if v not in fixed]
    layout = nx.spring_layout(H, pos=fixed, fixed=boundary, seed=0) if interior else fixed
    fig, axes = axes_for(ax, size=(5.0, 5.0))
    for u, v in H.edges():
        if u in layout and v in layout:
            (x0, y0), (x1, y1) = layout[u], layout[v]
            axes.plot([x0, x1], [y0, y1], color=MUTED, linewidth=1.0, zorder=1)
    axes.scatter(
        [layout[b][0] for b in boundary], [layout[b][1] for b in boundary], s=50, color=INK, zorder=3
    )
    for b, label in zip(boundary, range(1, n + 1), strict=True):
        axes.text(1.12 * layout[b][0], 1.12 * layout[b][1], str(label), ha="center", va="center", color=TEXT)
    for v in interior:
        white = G.color.get(v) == "w"
        axes.scatter(
            [layout[v][0]],
            [layout[v][1]],
            s=80,
            facecolors=PAPER if white else INK,
            edgecolors=INK,
            linewidths=1.2,
            zorder=2,
        )
    axes.set_xlim(-1.3, 1.3)
    axes.set_ylim(-1.3, 1.3)
    axes.set_aspect("equal")
    axes.axis("off")
    return result(fig, axes, ax)


def plot_necklace(neck: Sequence[Sequence[int]], ax: Axes | None = None) -> Figure | Axes:
    """The necklace of a positroid: one row per position ``i`` with its bases ``I_i`` written out.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_necklace([(1, 2), (2, 3), (3, 4), (1, 4)])
    >>> len(fig.axes[0].texts)
    4
    """
    if not neck:
        from amplituhedron.core.errors import ValidationError

        raise ValidationError("the necklace is empty")
    fig, axes = axes_for(ax, size=(4.0, 0.5 + 0.45 * len(neck)))
    for i, subset in enumerate(neck, start=1):
        text = "{" + ", ".join(str(c) for c in subset) + "}"
        axes.text(0.0, -i, f"I_{i} = {text}", va="center", color=TEXT, fontsize=10)
    axes.set_xlim(-0.1, 2.0)
    axes.set_ylim(-len(neck) - 0.6, 0.6)
    axes.axis("off")
    axes.set_title("Necklace")
    return result(fig, axes, ax)


def plot_bridge_ladder(f: Any, ax: Axes | None = None) -> Figure | Axes:
    """Ladder of the bridge decomposition: vertical strands with horizontal bridges in order of application.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> from amplituhedron.positroids.affine import as_affine
    >>> fig = plot_bridge_ladder(as_affine((2, 5, 4, 7)))
    >>> len(fig.axes[0].lines) >= 4
    True
    """
    decomposition = bridge_decomposition(f)
    n = len(tuple(f.values))
    fig, axes = axes_for(ax, size=(4.0, 4.0))
    for i in range(1, n + 1):
        axes.plot([i, i], [0, -len(decomposition.bridges) - 1], color=MUTED, linewidth=1.0)
        axes.text(i, 0.4, str(i), ha="center", color=TEXT)
    for step, (a, c) in enumerate(decomposition.bridges, start=1):
        y = -step
        axes.plot([a, c], [y, y], color=VERMILION, linewidth=2.0)
    axes.set_xlim(0.5, n + 0.5)
    axes.set_ylim(-len(decomposition.bridges) - 1, 1)
    axes.axis("off")
    axes.set_title("Bridge ladder")
    return result(fig, axes, ax)
