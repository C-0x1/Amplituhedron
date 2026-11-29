import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.experiments_plot import (
    plot_benchmark_comparison,
    plot_convergence,
    plot_histogram,
    plot_scaling,
    plot_sweep,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_sweep_has_one_line_per_series_and_legend():
    rows = [{"n": 1, "v": 2, "k": "a"}, {"n": 2, "v": 3, "k": "a"}, {"n": 1, "v": 5, "k": "b"}]
    fig = plot_sweep(rows, "n", "v", series="k")
    assert len(fig.axes[0].lines) == 2
    assert fig.axes[0].get_legend() is not None
    with pytest.raises(ValidationError):
        plot_sweep([], "n", "v")


def test_convergence_uses_a_log_error_axis():
    fig = plot_convergence([{"digits": 10, "rel_error": 1e-5}, {"digits": 20, "rel_error": 1e-15}])
    assert fig.axes[0].get_yscale() == "log"


def test_scaling_with_fitted_power_law():
    fig = plot_scaling([10, 20, 40], [1.0, 4.0, 16.0], exponent=2.0)
    assert len(fig.axes[0].lines) == 2
    assert fig.axes[0].get_xscale() == "log"
    with pytest.raises(ValidationError):
        plot_scaling([10], [1.0])


def test_benchmark_comparison_labels_every_bar():
    fig = plot_benchmark_comparison({"numpy": 0.5, "thread": 0.2, "jax": 0.1})
    assert len(fig.axes[0].texts) == 3
    assert len(fig.axes[0].patches) == 3


def test_histogram_bins_and_validation():
    fig = plot_histogram([1.0, 2.0, 2.5, 3.0], bins=3)
    assert len(fig.axes[0].patches) == 3
    with pytest.raises(ValidationError):
        plot_histogram([])
