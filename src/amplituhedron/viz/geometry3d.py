"""Static three-dimensional drawings: cyclic polytopes, point clouds, moment curves and shadows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull, QhullError

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import to_float
from amplituhedron.viz._common import annotate_projection, result
from amplituhedron.viz.palette import COBALT, INK, MUTED, PAPER, VERMILION

__all__ = [
    "plot_cyclic_polytope_3d",
    "plot_m4_projection",
    "plot_moment_curve",
    "plot_point_cloud_3d",
]
__features__ = ()


def _axes3d(ax: Axes | None) -> tuple[Any, Any]:
    if ax is not None:
        if ax.name != "3d":
            raise ValidationError("a three-dimensional drawing needs a 3D axes")
        return ax.figure, ax
    fig = plt.figure(figsize=(6.0, 5.0))
    fig.patch.set_facecolor(PAPER)
    axes = fig.add_subplot(projection="3d")
    axes.set_facecolor(PAPER)
    return fig, axes


def _style3d(axes: Any) -> None:
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.pane.set_facecolor(PAPER)
        axis.pane.set_edgecolor(MUTED)
    axes.tick_params(colors=MUTED)


def _hull_faces(points: np.ndarray) -> ConvexHull | None:
    try:
        return ConvexHull(points)
    except QhullError:
        return None


def plot_cyclic_polytope_3d(Z: Any, ax: Axes | None = None) -> Figure | Axes:
    """Facets of the convex hull of the points ``(x, y, z)`` of rows ``(1, x, y, z)``, drawn translucent.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> Z = [[1, t, t * t, t**3] for t in range(1, 7)]
    >>> fig = plot_cyclic_polytope_3d(Z)
    >>> len(fig.axes[0].collections) >= 1
    True
    >>> plt.close(fig)
    """
    B = to_float(Z)
    if B.shape[1] != 4:
        raise ValidationError("a three-dimensional polytope needs rows (1, x, y, z)")
    points = B[:, 1:] / B[:, :1]
    fig, axes = _axes3d(ax)
    hull = _hull_faces(points)
    if hull is not None:
        triangles = [points[simplex] for simplex in hull.simplices]
        faces = Poly3DCollection(triangles, facecolor=COBALT, edgecolor=INK, linewidths=0.6, alpha=0.25)
        axes.add_collection3d(faces)
    axes.scatter(points[:, 0], points[:, 1], points[:, 2], s=20, color=INK)
    _style3d(axes)
    return result(fig, axes, ax)


def plot_point_cloud_3d(coords: Any, projection: str, ax: Axes | None = None) -> Figure | Axes:
    """Scatter of projected three-dimensional points with the projection disclaimer.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> fig = plot_point_cloud_3d([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "x, y, z")
    >>> len(fig.axes[0].collections)
    1
    >>> plt.close(fig)
    """
    P = np.asarray(coords, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValidationError("need an array of 3D points")
    fig, axes = _axes3d(ax)
    axes.scatter(P[:, 0], P[:, 1], P[:, 2], s=8, color=COBALT, alpha=0.6)
    _style3d(axes)
    annotate_projection(axes, projection)
    return result(fig, axes, ax)


def plot_moment_curve(ts: Sequence[float], ax: Axes | None = None) -> Figure | Axes:
    """The moment curve ``t -> (t, t^2, t^3)`` at the given parameters.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> fig = plot_moment_curve([0.0, 0.5, 1.0])
    >>> len(fig.axes[0].lines)
    1
    >>> plt.close(fig)
    """
    t = np.asarray(list(ts), dtype=float)
    if t.size < 2:
        raise ValidationError("the moment curve needs at least two parameters")
    fig, axes = _axes3d(ax)
    axes.plot(t, t**2, t**3, color=VERMILION, linewidth=2.0)
    axes.scatter(t, t**2, t**3, s=14, color=INK)
    _style3d(axes)
    return result(fig, axes, ax)


def plot_m4_projection(Z: Any, axes: Sequence[int] = (1, 2, 3), ax: Axes | None = None) -> Figure | Axes:
    """Shadow of a four-dimensional cyclic polytope on three chosen coordinates, with its hull when it exists.

    ``axes`` names three of the four affine coordinates ``x1..x4`` (1-based).  The drawing is a shadow:
    it is not the four-dimensional polytope, and is labelled as a projection.

    Examples
    --------
    >>> import matplotlib; matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> Z = [[1, t, t * t, t**3, t**4] for t in range(1, 8)]
    >>> fig = plot_m4_projection(Z)
    >>> len(fig.axes[0].collections) >= 1
    True
    >>> plt.close(fig)
    """
    B = to_float(Z)
    if B.shape[1] != 5:
        raise ValidationError("a four-dimensional polytope needs rows (1, x1, x2, x3, x4)")
    if len(set(axes)) != 3 or any(a not in (1, 2, 3, 4) for a in axes):
        raise ValidationError("choose three distinct coordinates among 1, 2, 3, 4")
    points = (B[:, 1:] / B[:, :1])[:, [a - 1 for a in axes]]
    fig, ax3 = _axes3d(ax)
    hull = _hull_faces(points)
    if hull is not None:
        faces = Poly3DCollection(
            [points[s] for s in hull.simplices], facecolor=COBALT, alpha=0.2, edgecolor=INK
        )
        ax3.add_collection3d(faces)
    ax3.scatter(points[:, 0], points[:, 1], points[:, 2], s=20, color=INK)
    _style3d(ax3)
    annotate_projection(ax3, f"coordinates x{axes[0]}, x{axes[1]}, x{axes[2]} of a 4-dimensional polytope")
    return result(fig, ax3, ax)
