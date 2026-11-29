"""Two-dimensional drawings of cyclic polygons, point clouds, sign-flip regions and boundary brackets."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import Subset, shape, to_float
from amplituhedron.tree.membership import flip_sequence
from amplituhedron.viz._common import annotate_projection, axes_for, result, style
from amplituhedron.viz.palette import COBALT, INK, MUTED, TEXT, VERMILION, diverging_cmap

__all__ = [
    "plot_boundary_brackets",
    "plot_point_cloud_2d",
    "plot_polygon",
    "plot_sign_flip_regions",
]

PROJECTION_2D = "affine chart (1, x, y)"


def _chart_points(Z: Any) -> np.ndarray:
    B = to_float(Z)
    if B.shape[1] != 3:
        raise ValidationError(f"a polygon needs rows (1, x, y); got {B.shape[0]} rows of length {B.shape[1]}")
    return B[:, 1:] / B[:, :1]


def plot_polygon(
    Z: Any,
    Y: Any | None = None,
    triangulation: Iterable[Sequence[int]] | None = None,
    ax: Axes | None = None,
) -> Figure | Axes:
    """The cyclic polygon with vertices labelled ``1..n``, an optional point ``Y`` and an optional fan.

    ``triangulation`` lists triangles as triples of 1-based vertex labels.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> Z = [[1, t, t * t] for t in range(1, 6)]
    >>> fig = plot_polygon(Z)
    >>> len([t for t in fig.axes[0].texts if t.get_text().isdigit()])
    5
    """
    points = _chart_points(Z)
    fig, axes = axes_for(ax, size=(5.0, 5.0))
    axes.add_patch(Polygon(points, closed=True, facecolor=COBALT, alpha=0.08, edgecolor=INK, linewidth=1.2))
    for index, (x, y) in enumerate(points, start=1):
        axes.scatter([x], [y], s=30, color=INK, zorder=3)
        axes.annotate(str(index), (x, y), xytext=(5, 5), textcoords="offset points", color=TEXT, fontsize=10)
    if triangulation is not None:
        for triangle in triangulation:
            corners = [points[label - 1] for label in triangle]
            axes.add_patch(
                Polygon(corners, closed=True, fill=False, edgecolor=MUTED, linestyle="--", linewidth=0.9)
            )
    if Y is not None:
        row = to_float(Y)[0]
        axes.scatter([row[1] / row[0]], [row[2] / row[0]], marker="x", s=60, color=VERMILION, zorder=4)
    axes.set_aspect("equal")
    axes.autoscale_view()
    style(axes)
    annotate_projection(axes, PROJECTION_2D)
    return result(fig, axes, ax)


def plot_point_cloud_2d(
    coords: Any, projection: str, color_by: Sequence[float] | None = None, ax: Axes | None = None
) -> Figure | Axes:
    """Scatter plot of projected points, optionally coloured by a numeric value, with the disclaimer.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_point_cloud_2d([[0.0, 1.0], [1.0, 0.0]], "x, y")
    >>> len(fig.axes[0].collections)
    1
    """
    P = np.asarray(coords, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValidationError("need an array of 2D points")
    fig, axes = axes_for(ax)
    values = np.asarray(color_by, dtype=float) if color_by is not None else None
    if values is None:
        axes.scatter(P[:, 0], P[:, 1], s=10, color=COBALT, alpha=0.6, edgecolors="none")
    else:
        mappable = axes.scatter(P[:, 0], P[:, 1], s=10, c=values, cmap=diverging_cmap(), edgecolors="none")
        fig.colorbar(mappable, ax=axes, fraction=0.046, pad=0.04)
    style(axes)
    annotate_projection(axes, projection)
    return result(fig, axes, ax)


def _sign_changes(values: Sequence[Fraction]) -> int:
    signs = [1 if v > 0 else (-1 if v < 0 else 0) for v in values]
    nonzero = [s for s in signs if s != 0]
    return sum(1 for a, b in zip(nonzero, nonzero[1:], strict=False) if a != b)


def plot_sign_flip_regions(Z: Any, k: int, ax: Axes | None = None, resolution: int = 40) -> Figure | Axes:
    """Number of sign flips of the bracket sequence over a grid of points ``Y = (1, x, y)`` (k = 1 only).

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> Z = [[1, t, t * t] for t in range(1, 6)]
    >>> fig = plot_sign_flip_regions(Z, 1, resolution=8)
    >>> len(fig.axes[0].collections) >= 1
    True
    """
    if k != 1:
        raise ValidationError("sign-flip regions are drawn for k = 1 only")
    _, width = shape(Z)
    if width != 3:
        raise ValidationError("a k = 1 polygon needs rows of length 3")
    xs = np.linspace(-2.0, 2.0, resolution)
    ys = np.linspace(-2.0, 2.0, resolution)
    counts = np.zeros((resolution, resolution))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            Yrow = [[Fraction(1), Fraction(x).limit_denominator(1000), Fraction(y).limit_denominator(1000)]]
            counts[i, j] = _sign_changes(flip_sequence(Yrow, Z, 2))
    fig, axes = axes_for(ax, size=(5.0, 5.0))
    contours = axes.contourf(
        xs, ys, counts, levels=np.arange(-0.5, counts.max() + 1.5), cmap=diverging_cmap()
    )
    fig.colorbar(contours, ax=axes, fraction=0.046, pad=0.04, label="sign flips")
    axes.set_aspect("equal")
    style(axes)
    annotate_projection(axes, PROJECTION_2D)
    return result(fig, axes, ax)


def plot_boundary_brackets(values: dict[Subset, Any], ax: Axes | None = None) -> Figure | Axes:
    """Bars of the boundary brackets, each labelled with its value and sign, so colour is never the only cue.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_boundary_brackets({(1, 2): Fraction(1, 2), (2, 3): Fraction(-1, 3)})
    >>> [t.get_text() for t in fig.axes[0].texts]
    ['+ 1/2', '− 1/3']
    """
    if not values:
        raise ValidationError("there are no boundary brackets to draw")
    fig, axes = axes_for(ax)
    labels = ["".join(str(c) for c in key) for key in values]
    numbers = [float(v) for v in values.values()]
    colours = [COBALT if v >= 0 else VERMILION for v in numbers]
    axes.bar(range(len(numbers)), numbers, color=colours, width=0.35)
    for index, value in enumerate(values.values()):
        sign = "+" if value >= 0 else "−"
        axes.text(
            index, float(value), f"{sign} {abs(value)}", ha="center", va="bottom", color=TEXT, fontsize=8
        )
    axes.set_xticks(range(len(labels)), labels=labels)
    axes.axhline(0.0, color=MUTED, linewidth=0.8)
    style(axes)
    return result(fig, axes, ax)
