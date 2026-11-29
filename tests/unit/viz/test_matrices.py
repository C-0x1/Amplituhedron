from fractions import Fraction

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from amplituhedron.core.errors import ValidationError
from amplituhedron.viz.matrices import plot_matrix, plot_minor_signs, plot_minors_bar, plot_positivity_margin


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


POSITIVE_2x4 = [[1, 1, 1, 1], [0, 1, 2, 3]]


def test_plot_matrix_returns_figure_or_supplied_axes():
    fig = plot_matrix([[1, -1], [0, Fraction(1, 2)]], title="sample")
    assert isinstance(fig, Figure)
    assert fig.axes[0].get_title() == "sample"
    plt.close(fig)
    _, ax = plt.subplots()
    assert plot_matrix(POSITIVE_2x4, ax=ax) is ax


def test_minor_signs_have_one_label_per_minor():
    fig = plot_minor_signs(POSITIVE_2x4)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert len(labels) == 6
    assert all(label.endswith("+") or label.endswith("0") or label.endswith("−") for label in labels)


def test_minor_signs_show_negative_and_zero_minors():
    negative = [t.get_text() for t in plot_minor_signs([[1, 0, 1], [1, 1, 0]]).axes[0].texts]
    assert any(label.endswith("−") for label in negative)
    zero = [t.get_text() for t in plot_minor_signs([[1, 1, 0], [1, 1, 1]]).axes[0].texts]
    assert any(label.endswith("0") for label in zero)


def test_minors_bar_has_one_bar_per_minor_and_log_option():
    fig = plot_minors_bar(POSITIVE_2x4)
    assert len(fig.axes[0].patches) == 6
    logged = plot_minors_bar(POSITIVE_2x4, log=True)
    assert logged.axes[0].get_yscale() == "log"


def test_positivity_margin_along_a_path():
    path = [[[1, 0], [0, 1]], [[1, 0], [0, 0.5]], [[1, 0], [0, -1]]]
    fig = plot_positivity_margin(path)
    assert len(fig.axes[0].lines) == 2
    with pytest.raises(ValidationError):
        plot_positivity_margin([])


def test_closing_returned_figures_leaves_none_open():
    figs = [plot_matrix(POSITIVE_2x4), plot_minor_signs(POSITIVE_2x4), plot_minors_bar(POSITIVE_2x4)]
    for fig in figs:
        plt.close(fig)
    assert plt.get_fignums() == []


def test_supplied_axes_are_used_for_every_function():
    _, ax = plt.subplots()
    assert isinstance(plot_minors_bar(POSITIVE_2x4, ax=ax), Axes)
    assert plot_minor_signs(POSITIVE_2x4, ax=ax) is ax
    assert plot_positivity_margin([POSITIVE_2x4], ax=ax) is ax
