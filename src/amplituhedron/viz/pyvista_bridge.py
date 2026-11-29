"""Optional PyVista meshes of convex polytopes, for off-screen rendering and interactive windows."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from amplituhedron.core.errors import ValidationError, require
from amplituhedron.core.types import to_float
from amplituhedron.viz.palette import COBALT, INK

__all__ = ["plot_polytope", "polytope_mesh", "pyvista_available"]
__features__ = ()


def pyvista_available() -> bool:
    """Whether the optional PyVista package can be found.

    Examples
    --------
    >>> isinstance(pyvista_available(), bool)
    True
    """
    return importlib.util.find_spec("pyvista") is not None


def _points(Z: Any) -> np.ndarray:
    B = to_float(Z)
    if B.ndim != 2 or B.shape[1] != 4:
        raise ValidationError("a three-dimensional polytope needs rows (1, x, y, z)")
    return B[:, 1:] / B[:, :1]


def polytope_mesh(Z: Any) -> Any:
    """PyVista ``PolyData`` of the convex hull of the points of ``Z``.

    Parameters
    ----------
    Z
        Rows ``(1, x, y, z)``, one per vertex.

    Returns
    -------
    pyvista.PolyData
        Triangular facets of the hull.

    Raises
    ------
    ValidationError
        If the rows have the wrong shape or the points do not span three dimensions.
    OptionalDependencyError
        If PyVista is not installed (extra ``viz3d``).

    Examples
    --------
    >>> from amplituhedron.core.errors import OptionalDependencyError
    >>> try:
    ...     polytope_mesh([[1, t, t * t, t**3] for t in range(1, 7)]).n_points
    ... except OptionalDependencyError:
    ...     "pyvista missing"
    'pyvista missing'
    """
    points = _points(Z)
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValidationError("the points do not span a three-dimensional polytope") from exc
    pv = require("pyvista", "viz3d")
    faces = np.hstack([np.full((len(hull.simplices), 1), 3), hull.simplices]).ravel()
    return pv.PolyData(points, faces)


def plot_polytope(Z: Any, off_screen: bool = True) -> Any:
    """PyVista plotter showing the hull of ``Z``.

    Parameters
    ----------
    Z
        Rows ``(1, x, y, z)``, one per vertex.
    off_screen
        Render without opening a window.  The caller can then save a screenshot or call ``show``.

    Returns
    -------
    pyvista.Plotter
        The plotter holding the mesh.  When ``off_screen`` is false the window is opened first.

    Raises
    ------
    OptionalDependencyError
        If PyVista is not installed (extra ``viz3d``).

    Examples
    --------
    >>> from amplituhedron.core.errors import OptionalDependencyError
    >>> try:
    ...     plot_polytope([[1, t, t * t, t**3] for t in range(1, 7)])
    ... except OptionalDependencyError:
    ...     "pyvista missing"
    'pyvista missing'
    """
    mesh = polytope_mesh(Z)
    pv = require("pyvista", "viz3d")
    plotter = pv.Plotter(off_screen=off_screen)
    plotter.add_mesh(mesh, color=COBALT, opacity=0.35, show_edges=True, edge_color=INK)
    if not off_screen:
        plotter.show()
    return plotter
