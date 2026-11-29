"""Optional PyVista bridge: mesh and plotter when the package is present, a clear error when it is not."""

from __future__ import annotations

import sys

import pytest

from amplituhedron.core.errors import OptionalDependencyError, ValidationError
from amplituhedron.viz.pyvista_bridge import plot_polytope, polytope_mesh, pyvista_available

Z3 = [[1, t, t * t, t**3] for t in range(1, 7)]


def test_missing_pyvista_is_reported_with_its_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    assert pyvista_available() is False
    with pytest.raises(OptionalDependencyError, match="viz3d"):
        polytope_mesh(Z3)
    with pytest.raises(OptionalDependencyError, match="viz3d"):
        plot_polytope(Z3)


def test_wrong_shape_is_refused_before_the_optional_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ValidationError, match="rows"):
        polytope_mesh([[1, 2, 3], [1, 4, 5]])


def test_degenerate_points_are_refused(monkeypatch):
    pytest.importorskip("pyvista")
    flat = [[1, t, 2 * t, 0] for t in range(1, 6)]
    with pytest.raises(ValidationError, match="three-dimensional"):
        polytope_mesh(flat)


def test_mesh_has_one_point_per_vertex_when_pyvista_installed():
    pytest.importorskip("pyvista")
    mesh = polytope_mesh(Z3)
    assert mesh.n_points == 6
    assert mesh.n_cells > 0


def test_plot_polytope_returns_off_screen_plotter_when_pyvista_installed():
    pytest.importorskip("pyvista")
    plotter = plot_polytope(Z3, off_screen=True)
    try:
        assert plotter.renderer is not None
    finally:
        plotter.close()
