import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.geometry3d import (
    plot_cyclic_polytope_3d,
    plot_m4_projection,
    plot_moment_curve,
    plot_point_cloud_3d,
)

Z3 = [[1, t, t * t, t**3] for t in range(1, 7)]
Z4 = [[1, t, t * t, t**3, t**4] for t in range(1, 8)]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_cyclic_polytope_has_hull_facets():
    fig = plot_cyclic_polytope_3d(Z3)
    assert fig.axes[0].collections
    assert fig.axes[0].name == "3d"


def test_point_cloud_carries_projection_note():
    fig = plot_point_cloud_3d([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], "x, y, z")
    texts = [t.get_text() for t in fig.texts]
    assert any("Projection" in text for text in texts)


def test_moment_curve_is_one_line():
    fig = plot_moment_curve([0.0, 0.25, 0.5, 1.0])
    assert len(fig.axes[0].lines) == 1
    with pytest.raises(ValidationError):
        plot_moment_curve([0.0])


def test_m4_shadow_is_labelled_as_projection():
    fig = plot_m4_projection(Z4, axes=(1, 2, 3))
    assert any("Projection" in t.get_text() for t in fig.texts)
    with pytest.raises(ValidationError):
        plot_m4_projection(Z4, axes=(1, 1, 2))


def test_wrong_shapes_and_2d_axes_are_refused():
    with pytest.raises(ValidationError):
        plot_cyclic_polytope_3d([[1, 2, 3]])
    _, ax2 = plt.subplots()
    with pytest.raises(ValidationError):
        plot_moment_curve([0.0, 1.0], ax=ax2)


def test_supplied_three_d_axes_are_used():
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    assert plot_cyclic_polytope_3d(Z3, ax=ax) is ax
