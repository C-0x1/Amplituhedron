import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import as_affine
from amplituhedron.positroids.le_diagram import enumerate_le_diagrams
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.viz.diagrams import (
    plot_bridge_ladder,
    plot_chord_diagram,
    plot_le_diagram,
    plot_necklace,
    plot_plabic,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_le_diagram_has_one_box_per_entry():
    diagram = enumerate_le_diagrams(2, 4)[0]
    fig = plot_le_diagram(diagram)
    assert len(fig.axes[0].patches) == 2 * 2


def test_chord_diagram_marks_loops_and_arrows():
    fig = plot_chord_diagram(as_affine((2, 5, 4, 7)))
    assert len(fig.axes[0].patches) >= 4


def test_chord_diagram_puts_loop_and_coloop_markers_on_the_circle():
    fig = plot_chord_diagram(as_affine((1, 3, 5, 7, 9)))
    loop = fig.axes[0].collections[0].get_offsets()[0]
    assert tuple(round(float(value), 12) for value in loop) == (0.0, 1.0)
    fig = plot_chord_diagram(as_affine((2, 3, 4, 6, 10)))
    coloop = fig.axes[0].collections[0].get_offsets()[0]
    assert round(float(coloop[0] ** 2 + coloop[1] ** 2), 12) == 1.0


def test_plabic_graph_draws_n_boundary_markers():
    G = PlabicGraph.from_affine(as_affine((2, 5, 4, 7)))
    fig = plot_plabic(G)
    assert len(fig.axes[0].collections[0].get_offsets()) == 4


def test_necklace_has_one_line_per_position():
    fig = plot_necklace([(1, 2), (2, 3), (3, 4), (1, 4)])
    assert len(fig.axes[0].texts) == 4
    with pytest.raises(ValidationError):
        plot_necklace([])


def test_bridge_ladder_strands_and_bridges():
    fig = plot_bridge_ladder(as_affine((2, 5, 4, 7)))
    assert len(fig.axes[0].lines) >= 4


def test_supplied_axes_are_used():
    _, ax = plt.subplots()
    assert plot_chord_diagram(as_affine((2, 5, 4, 7)), ax=ax) is ax
    assert plot_necklace([(1, 2)], ax=ax) is ax
