import matplotlib.pyplot as plt
import pytest

from amplituhedron.cluster.exploration import explore
from amplituhedron.cluster.quiver import Quiver
from amplituhedron.cluster.rectangles import rectangles_seed_symbolic
from amplituhedron.core.errors import ValidationError
from amplituhedron.physics.momentum_twistors import positive_twistors
from amplituhedron.viz.physics_plot import (
    plot_box_function,
    plot_cross_ratio_scan,
    plot_exchange_graph,
    plot_quiver,
    plot_soft_limit,
    plot_triangulation,
    plot_twistor_configuration,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_twistor_configuration_labels_each_twistor():
    fig = plot_twistor_configuration(positive_twistors(6))
    assert len([t for t in fig.axes[0].texts if t.get_text().isdigit()]) == 6
    with pytest.raises(ValidationError):
        plot_twistor_configuration([[1, 2, 3]])


def test_cross_ratio_scan_has_grid_image():
    fig = plot_cross_ratio_scan(lambda u, v: u + v, [0.1, 0.2, 0.3], [0.4, 0.5])
    assert fig.axes[0].images[0].get_array().shape == (2, 3)


def test_soft_limit_is_log_log():
    fig = plot_soft_limit([1.0, 0.5, 0.25], [1.0, 0.1, 0.01])
    assert fig.axes[0].get_xscale() == "log" and fig.axes[0].get_yscale() == "log"
    with pytest.raises(ValidationError):
        plot_soft_limit([1.0], [1.0, 2.0])


def test_box_function_grid_marks_outside_points_nan():
    import numpy as np

    fig = plot_box_function(resolution=6)
    mesh = fig.axes[0].collections[0]
    data = np.ma.filled(mesh.get_array(), np.nan)
    assert data.shape == (6, 6)
    assert np.isfinite(data).any()


def test_box_function_cells_sit_at_their_logarithmic_coordinates():
    """The closed form applies below sqrt(x) + sqrt(y) = 1; the cell nearest (1, 1) must be empty."""
    import numpy as np

    resolution = 12
    fig = plot_box_function(resolution=resolution)
    mesh = fig.axes[0].collections[0]
    data = np.ma.filled(mesh.get_array(), np.nan)
    grid = np.logspace(np.log10(0.05), np.log10(2.0), resolution)
    near_one = int(np.argmin(abs(grid - 1.0)))
    assert np.isnan(data[near_one, near_one])
    assert np.isfinite(data[0, 0])
    assert fig.axes[0].get_xscale() == "log"
    xs = mesh.get_coordinates()[0, :, 0]
    assert xs[0] < grid[0] < xs[1] and xs[-2] < grid[-1] < xs[-1]


def test_quiver_draws_one_marker_per_vertex():
    fig = plot_quiver(Quiver([[0, 1, 0], [-1, 0, 1], [0, -1, 0]], frozen=[False, False, True]))
    assert sum(len(c.get_offsets()) for c in fig.axes[0].collections) == 3


def test_exchange_graph_draws_clusters():
    fig = plot_exchange_graph(explore(rectangles_seed_symbolic(2, 4)))
    assert fig.axes[0].collections
    assert "2 clusters" in fig.axes[0].get_title()


def test_triangulation_has_a_patch_per_triangle():
    fig = plot_triangulation([(1, 2, 3), (1, 3, 4), (1, 4, 5)], 5)
    assert len(fig.axes[0].patches) == 3
    with pytest.raises(ValidationError):
        plot_triangulation([], 2)
