"""Tests of the integral and cluster figures and of the helpers they share."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest

from amplituhedron.cluster.gr2n import triangulations
from amplituhedron.integrals.box import phi_closed
from amplituhedron.viz.gallery import _cluster_draw as cd
from amplituhedron.viz.gallery import g08_integrals_clusters
from amplituhedron.viz.palette import COBALT

IDS = ["box_function", "five_term", "quiver_gr36", "associahedron", "pentagon", "landau"]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g08_integrals_clusters, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g08_integrals_clusters, id, projected=id == "associahedron")


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g08_integrals_clusters, IDS, tmp_path)


def test_corners_run_clockwise_from_the_top():
    square = cd.corners(4)
    assert np.allclose(square, [[0, 1], [1, 0], [0, -1], [-1, 0]])
    assert np.allclose(np.linalg.norm(cd.corners(7), axis=1), 1.0)


def test_the_schlegel_layout_is_planar_with_a_pentagon_outside():
    graph, pos = cd.schlegel(6)
    assert cd.schlegel(6)[1] is pos
    assert graph.number_of_nodes() == 14 and graph.number_of_edges() == 21
    assert set(graph.nodes) == set(triangulations(6)) and cd.edge_crossings(graph, pos) == 0
    radii = sorted(float(np.hypot(*point)) for point in pos.values())
    assert radii[-5:] == pytest.approx([1.0] * 5) and radii[-6] < 0.9
    gaps = [np.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]) for a in pos for b in pos if a != b]
    assert min(gaps) > 0.25, "room for a glyph at every node"
    assert sorted(len(face) for face in cd.faces(graph)) == [4, 4, 4, 5, 5, 5, 5, 5, 5]


def test_edge_crossings_counts_a_crossing():
    graph = nx.Graph([("a", "b"), ("c", "d")])
    crossed = {"a": (0.0, 0.0), "b": (1.0, 1.0), "c": (0.0, 1.0), "d": (1.0, 0.0)}
    apart = {"a": (0.0, 0.0), "b": (1.0, 0.0), "c": (0.0, 1.0), "d": (1.0, 1.0)}
    assert cd.edge_crossings(graph, crossed) == 1 and cd.edge_crossings(graph, apart) == 0


def test_the_box_grid_is_symmetric_and_masked_where_the_root_is_not_real():
    grid, values = cd.box_grid()
    assert cd.box_grid()[1] is values and values.shape == (64, 64)
    assert np.allclose(values, values.T, equal_nan=True)
    x, y = grid[10], grid[20]
    assert values[20, 10] == pytest.approx(float(phi_closed(float(x), float(y), 16)))
    mask = (1 - grid[None, :] - grid[:, None]) ** 2 <= 4 * grid[None, :] * grid[:, None]
    assert (np.isnan(values) == mask).all() and np.nanmin(values) > 0


def test_five_term_residuals_stay_at_the_last_digit():
    table = cd.five_term_table(digits=(15, 40))
    assert sorted(table) == [15, 40] and all(len(values) == 25 for values in table.values())
    assert max(table[15]) < 1e-14 and max(table[40]) < 1e-39


def test_polygon_glyph_draws_one_outline_and_one_line_for_each_diagonal():
    fig, ax = plt.subplots()
    cd.polygon_glyph(ax, (0.0, 0.0), 1.0, 6, [(1, 3), (1, 4), (1, 5)], labels=True)
    counts = (len(ax.patches), len(ax.lines), [text.get_text() for text in ax.texts])
    plt.close(fig)
    assert counts == (1, 3, ["1", "2", "3", "4", "5", "6"])


def test_box_function_reports_the_comparison_with_the_integral():
    fig = g08_integrals_clusters.box_function()
    text = _all_text(fig)
    plt.close(fig)
    assert "agree to 50 digits" in fig.texts[0].get_text()
    assert "closed form   7.542229137811" in text and "integral        7.542229137811" in text
    assert any(line.endswith("status: numeric") for line in text)


def test_five_term_plots_the_worst_residual_under_the_guide():
    fig = g08_integrals_clusters.five_term()
    plot = next(ax for ax in fig.axes if len(ax.lines) == 2)
    guide, worst = (line.get_ydata() for line in plot.lines)
    text = _all_text(fig)
    plt.close(fig)
    assert len(worst) == 9 and (worst < 10 * guide).all() and (worst > 0).all()
    assert "always below ten units of the last digit: yes" in text


def test_quiver_gr36_draws_ten_vertices_and_thirteen_arrows():
    fig = g08_integrals_clusters.quiver_gr36()
    ax = fig.axes[0]
    labels = [text.get_text() for text in ax.texts]
    text = _all_text(fig)
    plt.close(fig)
    assert len(ax.patches) == 13 and len(ax.collections) == 10
    assert sorted(label for label in labels if len(label) == 3 and label.isdigit()) == sorted(
        ["123", "124", "125", "126", "134", "145", "156", "234", "345", "456"]
    )
    assert "4 mutable and 6 frozen coordinates" in text and "50 clusters, all reached by mutation" in text


def test_associahedron_draws_fourteen_glyphs_with_three_diagonals_each():
    fig = g08_integrals_clusters.associahedron()
    ax = fig.axes[0]
    diagonals = [line for line in ax.lines if line.get_color() == COBALT]
    edges = [line for line in ax.lines if line.get_color() != COBALT]
    text = _all_text(fig)
    plt.close(fig)
    assert len(ax.patches) == 14 and len(diagonals) == 42 and len(edges) == 21
    assert "3 square faces, 6 pentagonal faces" in text


def test_pentagon_labels_each_flip_with_the_two_coordinates_it_trades():
    fig = g08_integrals_clusters.pentagon()
    text = _all_text(fig)
    plt.close(fig)
    flips = [line for line in text if "↔" in line]
    assert len(flips) == 5 and len(set(flips)) == 5
    for line in flips:
        old, new = (name[1:] for name in line.split(" ↔ "))
        low, high = sorted((int(old[0]), int(old[1])))
        other = sorted((int(new[0]), int(new[1])))
        assert low < other[0] < high < other[1] or other[0] < low < other[1] < high, "the diagonals cross"
    assert "10 of 10 flips, each edge both ways, are" in text


def test_landau_marks_the_two_thresholds_and_only_one_is_physical():
    fig = g08_integrals_clusters.landau()
    text = _all_text(fig)
    plot = next(ax for ax in fig.axes if ax.lines)
    curve = plot.lines[0]
    xs, ys = curve.get_xdata(), curve.get_ydata()
    plt.close(fig)
    assert "only s = 9 is a physical threshold" in fig.texts[0].get_text()
    assert "s = 1:   α = (2, −1), one negative" in text and "s = 9:   α = (2/3, 1/3), both positive" in text
    assert np.allclose(ys, -(xs - 9) * (xs - 1) / 4) and "status: exact" in text
