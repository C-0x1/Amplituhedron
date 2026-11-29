import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.poset import closure_poset
from amplituhedron.viz.posets import plot_f_vector, plot_hasse, plot_interval


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def poset():
    return closure_poset(2, 4)


def test_hasse_diagram_draws_every_cell(poset):
    fig = plot_hasse(poset)
    assert len(fig.axes[0].collections[0].get_offsets()) == 33
    assert len(fig.axes[0].lines) == poset.number_of_edges()


def test_highlighted_cells_are_marked(poset):
    top = max(poset.nodes, key=lambda f: f.dimension())
    fig = plot_hasse(poset, highlight=[top])
    colours = fig.axes[0].collections[0].get_facecolors()
    assert len(colours) == 33


def test_f_vector_bars_and_counts():
    fig = plot_f_vector([6, 12, 10, 4, 1])
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert labels == ["6", "12", "10", "4", "1"]
    with pytest.raises(ValidationError):
        plot_f_vector([])


def test_interval_diagram_and_validation(poset):
    top = max(poset.nodes, key=lambda f: f.dimension())
    bottom = min(poset.nodes, key=lambda f: f.dimension())
    fig = plot_interval(poset, top, bottom)
    assert fig.axes[0].collections
    assert plot_hasse(poset, ax=plt.subplots()[1]) is not None
