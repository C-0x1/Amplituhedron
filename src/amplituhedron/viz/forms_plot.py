"""Drawings of canonical functions, spurious poles, residue structure and the adjoint curve for polygons."""

from __future__ import annotations

from typing import Any

import numpy as np
import sympy
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.types import to_float
from amplituhedron.forms.adjoint import (
    adjoint_polynomial,
    adjoint_value,
    denominator_value,
    edge_intersections,
)
from amplituhedron.forms.amplituhedron_k1 import omega_k1
from amplituhedron.viz._common import annotate_projection, axes_for, result, style
from amplituhedron.viz.palette import CATEGORICAL_LIGHT, COBALT, INK, TEXT, VERMILION, sequential_cmap

__all__ = [
    "plot_adjoint_curve",
    "plot_canonical_function",
    "plot_residue_structure",
    "plot_spurious_poles",
]

CHART = "affine chart (1, x, y)"


def _vertices(Z: Any) -> np.ndarray:
    B = to_float(Z)
    if B.shape[1] != 3:
        raise ValidationError("a polygon needs rows (1, x, y)")
    return B[:, 1:] / B[:, :1]


def _grid(points: np.ndarray, resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = points.min(axis=0)
    high = points.max(axis=0)
    pad = 0.05 * (high - low)
    xs = np.linspace(low[0] - pad[0], high[0] + pad[0], resolution)
    ys = np.linspace(low[1] - pad[1], high[1] + pad[1], resolution)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, np.column_stack([X.ravel(), Y.ravel()])


def _function_value(x: float, y: float, Z: Any) -> float:
    """The canonical function at ``(1, x, y)``, or NaN on an edge line of the polygon.

    A grid point can lie on a spurious pole of every fan; there the function is still finite and
    equals the adjoint divided by the product of the edge brackets.
    """
    try:
        return float(omega_k1([[1, x, y]], Z).value)
    except DegeneracyError:
        bottom = denominator_value([1, x, y], Z)
        return float(adjoint_value([1, x, y], Z) / bottom) if bottom != 0 else float("nan")


def plot_canonical_function(
    Z: Any, resolution: int = 200, log: bool = True, ax: Axes | None = None
) -> Figure | Axes:
    """Heat map of the canonical function inside the polygon; the exterior is masked with NaN.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_canonical_function([[1, t, t * t] for t in range(1, 6)], resolution=12)
    >>> bool(np.isnan(np.ma.getdata(fig.axes[0].images[0].get_array())).any())
    True
    """
    points = _vertices(Z)
    xs, ys, flat = _grid(points, resolution)
    # A closed path ignores its last vertex, so the first vertex is repeated to keep every edge.
    inside = MplPath(np.vstack([points, points[:1]]), closed=True).contains_points(flat)
    values = np.full(len(flat), np.nan)
    for index in np.flatnonzero(inside):
        x, y = flat[index]
        values[index] = _function_value(float(x), float(y), Z)
    grid = values.reshape(resolution, resolution)
    with np.errstate(divide="ignore", invalid="ignore"):
        shown = np.log10(np.where(grid > 0, grid, np.nan)) if log else grid
    fig, axes = axes_for(ax, size=(5.5, 5.0))
    image = axes.imshow(
        shown, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), cmap=sequential_cmap(), aspect="equal"
    )
    closed = np.vstack([points, points[:1]])
    axes.plot(closed[:, 0], closed[:, 1], color=INK, linewidth=1.2)
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="log10 Ω" if log else "Ω")
    style(axes)
    annotate_projection(axes, CHART)
    return result(fig, axes, ax)


def plot_spurious_poles(Z: Any, ref: int = 1, ax: Axes | None = None) -> Figure | Axes:
    """The polygon with the chords from vertex ``ref`` that carry the spurious poles of its fan (dashed).

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_spurious_poles([[1, t, t * t] for t in range(1, 6)], ref=1)
    >>> len(fig.axes[0].lines)
    3
    """
    points = _vertices(Z)
    n = len(points)
    if not 1 <= ref <= n:
        raise ValidationError(f"the reference vertex must be between 1 and {n}")
    fig, axes = axes_for(ax, size=(5.0, 5.0))
    closed = np.vstack([points, points[:1]])
    axes.plot(closed[:, 0], closed[:, 1], color=INK, linewidth=1.2)
    origin = points[ref - 1]
    for index in range(1, n + 1):
        if index in (ref, (ref % n) + 1, ((ref - 2) % n) + 1):
            continue
        target = points[index - 1]
        axes.plot(
            [origin[0], target[0]], [origin[1], target[1]], linestyle="--", color=VERMILION, linewidth=1.0
        )
    axes.scatter(points[:, 0], points[:, 1], color=INK, s=24, zorder=3)
    style(axes)
    annotate_projection(axes, CHART)
    return result(fig, axes, ax)


def plot_residue_structure(Z: Any, ax: Axes | None = None) -> Figure | Axes:
    """The polygon with each edge drawn in a separate colour and labelled by its vertex pair.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_residue_structure([[1, t, t * t] for t in range(1, 6)])
    >>> len(fig.axes[0].lines)
    5
    """
    points = _vertices(Z)
    n = len(points)
    fig, axes = axes_for(ax, size=(5.0, 5.0))
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        colour = CATEGORICAL_LIGHT[i % len(CATEGORICAL_LIGHT)]
        axes.plot([a[0], b[0]], [a[1], b[1]], color=colour, linewidth=2.2)
    axes.scatter(points[:, 0], points[:, 1], color=INK, s=20, zorder=3)
    style(axes)
    annotate_projection(axes, CHART)
    return result(fig, axes, ax)


def plot_adjoint_curve(Z: Any, resolution: int = 60, ax: Axes | None = None) -> Figure | Axes:
    """Zero set of the adjoint polynomial with the residual points (intersections of edge lines) marked.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> fig = plot_adjoint_curve([[1, t, t * t] for t in range(1, 6)], resolution=20)
    >>> len(fig.axes[0].collections) >= 1
    True
    """
    points = _vertices(Z)
    poly = adjoint_polynomial(Z)
    evaluate = sympy.lambdify(list(poly.gens), poly.as_expr(), "numpy")
    xs, ys, _ = _grid(points, resolution)
    X, Yg = np.meshgrid(xs, ys)
    field = np.asarray(evaluate(X, Yg), dtype=float) * np.ones_like(X)
    fig, axes = axes_for(ax, size=(5.5, 5.0))
    axes.contour(X, Yg, field, levels=[0.0], colors=[COBALT], linewidths=1.6)
    residual = []
    for vector in edge_intersections(Z):
        w, x, y = (float(v) for v in vector)
        if abs(w) > 1e-12:
            residual.append((x / w, y / w))
    if residual:
        R = np.asarray(residual)
        axes.scatter(R[:, 0], R[:, 1], marker="x", s=50, color=VERMILION, zorder=4, label="residual points")
    axes.scatter(points[:, 0], points[:, 1], color=INK, s=20, zorder=3)
    style(axes)
    axes.text(0.0, 1.01, "adjoint curve", transform=axes.transAxes, color=TEXT, fontsize=9, va="bottom")
    annotate_projection(axes, CHART)
    return result(fig, axes, ax)
