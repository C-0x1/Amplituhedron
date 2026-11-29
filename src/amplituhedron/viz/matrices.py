"""Drawings of matrices and their maximal minors: heat maps, sign tiles, bars and positivity margins."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import shape, to_exact, to_float
from amplituhedron.hpc.batched import minors_float
from amplituhedron.viz._common import axes_for, result, style
from amplituhedron.viz.palette import COBALT, MUTED, TEXT, VERMILION, diverging_cmap

__all__ = [
    "plot_matrix",
    "plot_minor_signs",
    "plot_minors_bar",
    "plot_positivity_margin",
]
__features__ = ("C1",)

ANNOTATE_LIMIT = 36


def plot_matrix(C: Any, title: str | None = None, ax: Axes | None = None) -> Figure | Axes:
    """Diverging heat map of a matrix centred at zero, with exact entries written in small matrices.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_matrix([[1, -1], [0, Fraction(1, 2)]])
    >>> len(fig.axes[0].images)
    1
    """
    A = to_float(C)
    exact = to_exact(C)
    fig, axes = axes_for(ax)
    limit = max(1e-12, float(np.max(np.abs(A))))
    image = axes.imshow(A, cmap=diverging_cmap(), norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit))
    if A.size <= ANNOTATE_LIMIT:
        for (r, c), _value in np.ndenumerate(A):
            label = str(exact[r][c])
            axes.text(c, r, label, ha="center", va="center", color=TEXT, fontsize=9)
    axes.set_xticks(range(A.shape[1]), labels=[str(c + 1) for c in range(A.shape[1])])
    axes.set_yticks(range(A.shape[0]), labels=[str(r + 1) for r in range(A.shape[0])])
    axes.grid(False)
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    if title:
        axes.set_title(title)
    return result(fig, axes, ax)


def plot_minor_signs(C: Any, ax: Axes | None = None) -> Figure | Axes:
    """One tile per maximal minor labelled with its column subset and its sign.

    Positive, zero and negative minors use different fills and written signs, so the meaning never
    depends on colour alone.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_minor_signs([[1, 1, 1], [0, 1, 2]])
    >>> len(fig.axes[0].texts)
    3
    """
    k, n = shape(C)
    rows = to_exact(C)
    fig, axes = axes_for(ax, size=(6.0, 2.0 + 0.4 * k))
    subsets = k_subsets(n, k)
    columns = max(1, min(len(subsets), 6))
    for index, subset in enumerate(subsets):
        value = _minor(rows, subset, k)
        sign = "+" if value > 0 else ("−" if value < 0 else "0")
        fill = {"+": COBALT, "−": VERMILION, "0": MUTED}[sign]
        x, y = index % columns, index // columns
        axes.add_patch(_tile(x, -y, fill))
        label = "".join(str(c) for c in subset)
        axes.text(x + 0.5, -y + 0.5, f"{label}  {sign}", ha="center", va="center", color="white", fontsize=10)
    axes.set_xlim(0, columns)
    axes.set_ylim(-((len(subsets) - 1) // columns) - 1, 1)
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_title(f"Signs of the {len(subsets)} maximal minors of a {k} × {n} matrix")
    return result(fig, axes, ax)


def _tile(x: float, y: float, fill: str) -> Rectangle:
    return Rectangle((x + 0.05, y + 0.05), 0.9, 0.9, facecolor=fill, edgecolor="none")


def _minor(rows: Sequence[Sequence[Fraction]], subset: tuple[int, ...], k: int) -> Fraction:
    return det([[rows[r][c - 1] for c in subset] for r in range(k)])


def plot_minors_bar(C: Any, log: bool = False, ax: Axes | None = None) -> Figure | Axes:
    """Thin bars of the absolute maximal minors, optionally on a logarithmic axis.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_minors_bar([[1, 1, 1], [0, 1, 2]])
    >>> len(fig.axes[0].patches)
    3
    """
    k, n = shape(C)
    rows = to_exact(C)
    subsets = k_subsets(n, k)
    magnitudes = [abs(float(_minor(rows, subset, k))) for subset in subsets]
    fig, axes = axes_for(ax)
    positions = np.arange(len(subsets))
    axes.bar(positions, magnitudes, width=0.35, color=COBALT)
    axes.set_xticks(positions, labels=["".join(str(c) for c in s) for s in subsets], rotation=0)
    if log:
        positive = [m for m in magnitudes if m > 0]
        if positive:
            axes.set_yscale("log")
            axes.set_ylim(bottom=min(positive) / 10)
    axes.set_ylabel("|minor|")
    style(axes)
    return result(fig, axes, ax)


def plot_positivity_margin(path: Sequence[Any], ax: Axes | None = None) -> Figure | Axes:
    """Smallest signed maximal minor along a path of matrices: positive means inside the positive part.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_positivity_margin([[[1, 0], [0, 1]], [[1, 0], [0, 0.5]]])
    >>> len(fig.axes[0].lines)
    2
    """
    stack = list(path)
    if not stack:
        raise ValidationError("the path has no matrices")
    margins = [float(np.min(minors_float(M))) for M in stack]
    fig, axes = axes_for(ax)
    steps = np.arange(len(margins))
    axes.plot(steps, margins, color=COBALT, marker="o", markersize=4)
    axes.axhline(0.0, color=VERMILION, linewidth=1.0)
    axes.set_xlabel("step along the path")
    axes.set_ylabel("smallest minor")
    style(axes)
    return result(fig, axes, ax)
