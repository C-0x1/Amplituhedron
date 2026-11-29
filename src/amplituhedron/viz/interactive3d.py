"""Interactive three-dimensional plotly figures: polytopes, clouds, the explorer and HTML export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.types import to_float
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.tree.point_cloud import boundary_samples, sample_images
from amplituhedron.viz.palette import CATEGORICAL_LIGHT, MUTED, PAPER, plotly_template

__all__ = [
    "amplituhedron_explorer",
    "cloud_figure",
    "polytope_figure",
    "to_html",
    "with_disclaimer",
]
__features__ = ("C2",)

DISCLAIMER = "Projection: the picture is a shadow in a three-dimensional chart, not the full object."


def _layout(fig: go.Figure, dark: bool = False) -> go.Figure:
    fig.update_layout(template=plotly_template(dark), margin={"l": 0, "r": 0, "t": 40, "b": 0})
    fig.update_scenes(bgcolor=PAPER)
    return fig


def _points(Z: Any) -> np.ndarray:
    B = to_float(Z)
    if B.shape[1] != 4:
        raise ValidationError("a three-dimensional polytope needs rows (1, x, y, z)")
    return B[:, 1:] / B[:, :1]


def polytope_figure(Z: Any) -> go.Figure:
    """Mesh of the convex hull of the points of ``Z`` (rows ``(1, x, y, z)``), with a vertex marker trace.

    Examples
    --------
    >>> fig = polytope_figure([[1, t, t * t, t**3] for t in range(1, 7)])
    >>> fig.data[0].type
    'mesh3d'
    """
    points = _points(Z)
    hull = ConvexHull(points)
    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            i=hull.simplices[:, 0],
            j=hull.simplices[:, 1],
            k=hull.simplices[:, 2],
            color=CATEGORICAL_LIGHT[0],
            opacity=0.25,
            name="hull",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="markers+text",
            text=[str(i) for i in range(1, len(points) + 1)],
            marker={"size": 4, "color": CATEGORICAL_LIGHT[0]},
            name="vertices",
        )
    )
    return _layout(fig)


def cloud_figure(coords: Any, projection: str, color: Any | None = None) -> go.Figure:
    """Interactive scatter of projected points, with the projection disclaimer in an annotation.

    Examples
    --------
    >>> fig = cloud_figure([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], "x, y, z")
    >>> fig.data[0].type
    'scatter3d'
    """
    P = np.asarray(coords, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValidationError("need an array of 3D points")
    fig = go.Figure(
        go.Scatter3d(
            x=P[:, 0],
            y=P[:, 1],
            z=P[:, 2],
            mode="markers",
            marker={"size": 3, "color": color if color is not None else CATEGORICAL_LIGHT[0], "opacity": 0.7},
            name="samples",
        )
    )
    return with_disclaimer(_layout(fig), projection)


def with_disclaimer(fig: go.Figure, projection: str) -> go.Figure:
    """Add the projection disclaimer as an annotation below the plot.

    Examples
    --------
    >>> fig = with_disclaimer(go.Figure(), "x, y, z")
    >>> "Projection" in fig.layout.annotations[0].text
    True
    """
    fig.add_annotation(
        text=f"{DISCLAIMER} Chart: {projection}.",
        xref="paper",
        yref="paper",
        x=0.0,
        y=-0.02,
        showarrow=False,
        font={"size": 11, "color": MUTED},
        align="left",
    )
    return fig


def amplituhedron_explorer(params: AmplituhedronParams, Z: Any, count: int = 200, seed: int = 0) -> go.Figure:
    """Interior images of random positive matrices, with samples from a boundary cell as a second trace.

    Interior and boundary samples appear as separate legend entries.  Only three-dimensional charts
    (``k m = 3``) are drawn.

    Examples
    --------
    >>> from amplituhedron.core.parameters import AmplituhedronParams
    >>> params = AmplituhedronParams(6, 1, 3)
    >>> Z = [[1, t, t * t, t**3] for t in range(1, 7)]
    >>> len(amplituhedron_explorer(params, Z, count=5, seed=1).data) >= 2
    True
    """
    if params.k * params.m != 3:
        raise ValidationError("the explorer draws three-dimensional charts only (k * m = 3)")
    interior = sample_images(params, Z, count, seed)["coords"]
    top = max(enumerate_cells(params.k, params.n), key=lambda f: f.dimension())
    faces = boundary_cells(top)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=interior[:, 0],
            y=interior[:, 1],
            z=interior[:, 2],
            mode="markers",
            marker={"size": 3, "color": CATEGORICAL_LIGHT[0], "opacity": 0.6},
            name="interior samples",
        )
    )
    if faces:
        boundary = boundary_samples(faces[0], Z, max(1, count // 5), seed)["coords"]
        fig.add_trace(
            go.Scatter3d(
                x=boundary[:, 0],
                y=boundary[:, 1],
                z=boundary[:, 2],
                mode="markers",
                marker={"size": 4, "color": CATEGORICAL_LIGHT[1], "opacity": 0.9},
                name="boundary-cell samples",
            )
        )
    return with_disclaimer(_layout(fig), f"k = {params.k}, m = {params.m}, n = {params.n}")


def to_html(fig: go.Figure, path: Path, include_plotlyjs: Any = "cdn") -> Path:
    """Write the figure as a standalone HTML file and return its path.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = to_html(go.Figure(), pathlib.Path(d) / "x.html")
    ...     "plotly" in out.read_text(encoding="utf-8").lower()
    True
    """
    target = Path(path)
    fig.write_html(str(target), include_plotlyjs=include_plotlyjs)
    return target
