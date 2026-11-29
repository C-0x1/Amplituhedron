import matplotlib.pyplot as plt
import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.forms_plot import (
    plot_adjoint_curve,
    plot_canonical_function,
    plot_residue_structure,
    plot_spurious_poles,
)

Z5 = [[1, t, t * t] for t in range(1, 6)]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_canonical_function_masks_the_exterior_with_nan():
    fig = plot_canonical_function(Z5, resolution=14)
    data = np.ma.getdata(fig.axes[0].images[0].get_array())
    assert np.isnan(data).any()
    assert np.isfinite(data).any()


def test_spurious_poles_are_drawn_as_chords():
    fig = plot_spurious_poles(Z5, ref=1)
    dashed = [line for line in fig.axes[0].lines if line.get_linestyle() == "--"]
    assert len(dashed) == 2  # from vertex 1 to vertices 3 and 4 of the pentagon
    with pytest.raises(ValidationError):
        plot_spurious_poles(Z5, ref=9)


def test_residue_structure_colours_each_edge():
    fig = plot_residue_structure(Z5)
    assert len(fig.axes[0].lines) == 5


def test_adjoint_curve_and_residual_points():
    fig = plot_adjoint_curve(Z5, resolution=16)
    assert fig.axes[0].collections
    assert fig.axes[0].get_title() == ""


def test_canonical_function_heat_map_covers_the_whole_polygon():
    """Every pixel inside the polygon is evaluated: the finite area matches the polygon area."""
    pentagon = [[1, t, t * t] for t in (-2, -1, 0, 1, 2)]
    resolution = 60
    fig = plot_canonical_function(pentagon, resolution=resolution)
    image = fig.axes[0].images[0]
    finite = np.isfinite(np.ma.filled(image.get_array(), np.nan)).sum()
    left, right, bottom, top = image.get_extent()
    pixel_area = (right - left) * (top - bottom) / resolution**2
    xs, ys = [-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]
    area = abs(sum(xs[i] * ys[(i + 1) % 5] - xs[(i + 1) % 5] * ys[i] for i in range(5))) / 2
    assert abs(finite * pixel_area - area) < 0.1 * area
    plt.close(fig)
