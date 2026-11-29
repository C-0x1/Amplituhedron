import plotly.graph_objects as go
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.viz.interactive3d import (
    amplituhedron_explorer,
    cloud_figure,
    polytope_figure,
    to_html,
    with_disclaimer,
)

Z3 = [[1, t, t * t, t**3] for t in range(1, 7)]


def test_polytope_mesh_has_one_vertex_per_point():
    fig = polytope_figure(Z3)
    mesh = next(trace for trace in fig.data if trace.type == "mesh3d")
    assert len(mesh.x) == 6


def test_cloud_figure_and_disclaimer_annotation():
    fig = cloud_figure([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], "x, y, z")
    assert fig.data[0].type == "scatter3d"
    assert any("Projection" in a.text for a in fig.layout.annotations)


def test_with_disclaimer_adds_annotation():
    fig = with_disclaimer(go.Figure(), "x, y, z")
    assert len(fig.layout.annotations) == 1


def test_explorer_has_interior_and_boundary_traces():
    params = AmplituhedronParams(6, 1, 3)
    fig = amplituhedron_explorer(params, Z3, count=12, seed=3)
    names = [trace.name for trace in fig.data]
    assert len(fig.data) >= 2
    assert "interior samples" in names and "boundary-cell samples" in names


def test_explorer_refuses_other_dimensions():
    with pytest.raises(ValidationError):
        amplituhedron_explorer(AmplituhedronParams(6, 1, 4), Z3, count=4, seed=1)


def test_html_export_contains_plotly(tmp_path):
    path = to_html(polytope_figure(Z3), tmp_path / "polytope.html", include_plotlyjs="cdn")
    assert "plotly" in path.read_text(encoding="utf-8").lower()
