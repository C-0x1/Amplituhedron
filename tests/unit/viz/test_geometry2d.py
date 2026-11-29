from fractions import Fraction

import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.geometry2d import (
    plot_boundary_brackets,
    plot_point_cloud_2d,
    plot_polygon,
    plot_sign_flip_regions,
)

Z5 = [[1, t, t * t] for t in range(1, 6)]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_polygon_labels_every_vertex_once():
    fig = plot_polygon(Z5)
    digits = [t.get_text() for t in fig.axes[0].texts if t.get_text().isdigit()]
    assert sorted(digits, key=int) == ["1", "2", "3", "4", "5"]


def test_polygon_with_point_and_fan_and_projection_note():
    fig = plot_polygon(Z5, Y=[[1, 2, 3]], triangulation=[(1, 2, 3), (1, 3, 4), (1, 4, 5)])
    assert len(fig.axes[0].patches) >= 4
    assert any("projection" in t.get_text().lower() for t in fig.axes[0].texts)


def test_point_cloud_and_projection_disclaimer():
    fig = plot_point_cloud_2d([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], "x, y", color_by=[0.0, 1.0, 2.0])
    assert any("projection" in t.get_text().lower() for t in fig.axes[0].texts)
    with pytest.raises(ValidationError):
        plot_point_cloud_2d([[0.0, 1.0, 2.0]], "x")


def test_sign_flip_regions_for_k_one_only():
    fig = plot_sign_flip_regions(Z5, 1, resolution=6)
    assert fig.axes[0].collections
    with pytest.raises(ValidationError):
        plot_sign_flip_regions(Z5, 2)


def test_boundary_brackets_show_values_and_signs():
    fig = plot_boundary_brackets({(1, 2): Fraction(1, 2), (2, 3): Fraction(-1, 3)})
    assert [t.get_text() for t in fig.axes[0].texts] == ["+ 1/2", "− 1/3"]
    with pytest.raises(ValidationError):
        plot_boundary_brackets({})


def test_polygon_rejects_wrong_rows():
    with pytest.raises(ValidationError):
        plot_polygon([[1, 2]])


def test_long_projection_disclaimer_wraps_inside_the_figure():
    label = "principal-component projection of a sixteen-dimensional chart of a large amplituhedron to 2D"
    fig = plot_point_cloud_2d([[0.0, 1.0], [1.0, 0.0]], label)
    text = next(t.get_text() for t in fig.axes[0].texts if t.get_text().startswith("Projection:"))
    lines = text.splitlines()
    assert len(lines) >= 2 and max(len(line) for line in lines) <= 16 * 6
    assert " ".join(lines).endswith(f"Chart: {label}.")


def test_disclaimer_is_written_inside_a_subfigure_too():
    fig = plt.figure(figsize=(8, 4))
    left, _right = fig.subfigures(1, 2)
    axes = left.subplots()
    plot_point_cloud_2d([[0.0, 1.0], [1.0, 0.0]], "x, y", ax=axes)
    assert any(t.get_text().startswith("Projection:") for t in axes.texts)
