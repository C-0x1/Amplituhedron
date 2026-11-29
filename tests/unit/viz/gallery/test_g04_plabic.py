"""Tests of the plabic graph figures and of the planar layout they share."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import face_labels, faces
from amplituhedron.viz.gallery import _plabic_draw as pd
from amplituhedron.viz.gallery import g04_plabic
from amplituhedron.viz.palette import COBALT

IDS = ["plabic_top24", "square_move", "face_labels36", "trips", "plabic_gallery", "boundary_poset_slice"]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g04_plabic, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g04_plabic, id)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g04_plabic, IDS, tmp_path)


@pytest.mark.parametrize(("k", "n"), [(2, 4), (2, 5), (3, 6)])
def test_the_layout_is_planar_and_follows_the_rotation_system(k, n):
    for cell in enumerate_cells(k, n):
        G = PlabicGraph.from_affine(cell)
        pos = pd.layout(G)
        assert pd.crossings(G, pos) == 0, cell.values
        assert pd.matches_rotation_system(G, pos), cell.values
        assert all(x * x + y * y < 1 for v, (x, y) in pos.items() if not isinstance(v, tuple))


def test_boundary_vertices_run_clockwise_from_the_top():
    points = pd.boundary_points(4)
    rounded = {v: (round(x, 12), round(y, 12)) for v, (x, y) in points.items()}
    assert rounded == {
        ("b", 1): (0.0, 1.0),
        ("b", 2): (1.0, 0.0),
        ("b", 3): (0.0, -1.0),
        ("b", 4): (-1.0, 0.0),
    }


def test_crossings_are_counted_in_a_drawing_that_has_one():
    G = PlabicGraph.from_affine((3, 4, 5, 6))
    pos = pd.layout(G)
    a, b = [v for v, colour in G.color.items() if colour == "w"]
    pos[a], pos[b] = pos[b], pos[a]
    assert pd.crossings(G, pos) > 0 and not pd.matches_rotation_system(G, pos)


def test_every_face_gets_its_own_label_position_inside_the_disk():
    for cell in enumerate_cells(2, 5):
        G = PlabicGraph.from_affine(cell)
        centres = pd.face_centres(G, pd.layout(G))
        assert len(centres) == len(faces(G))
        assert len({(round(x, 6), round(y, 6)) for x, y in centres}) == len(centres)
        assert all(x * x + y * y < 1 for x, y in centres)


def test_a_drawn_trip_ends_where_the_permutation_says():
    cell = AffinePermutation.top_cell(2, 5)
    G = PlabicGraph.from_affine(cell)
    fig, ax = plt.subplots()
    pos = pd.draw(ax, G)
    ends = [pd.draw_trip(ax, G, pos, start) for start in range(1, 6)]
    plt.close(fig)
    assert ends == [(cell(i) - 1) % 5 + 1 for i in range(1, 6)]
    assert pd.name((1, 3)) == "13"


def test_plabic_top24_quotes_the_counts_of_the_graph():
    fig = g04_plabic.plabic_top24()
    text = _all_text(fig)
    plt.close(fig)
    assert "4 internal vertices, 8 edges" in text and "5 faces = dimension 4 + 1" in text
    assert "1 → 3, 2 → 4, 3 → 1, 4 → 2" in text and "reduced: yes" in text
    assert sorted(t for t in text if len(t) == 2 and t.isdigit()) == ["12", "14", "23", "24", "34"]


def test_square_move_changes_exactly_one_label_and_states_a_true_relation():
    fig = g04_plabic.square_move()
    text = _all_text(fig)
    plt.close(fig)
    assert text.count("24") == 1 and text.count("13") == 1
    assert all(text.count(label) == 2 for label in ("12", "23", "34", "14"))
    assert any("unchanged" in line for line in text)
    assert any("p13 p24 = p12 p34 + p14 p23" in line for line in text)


def test_face_labels36_lists_the_labels_of_the_library():
    fig = g04_plabic.face_labels36()
    text = _all_text(fig)
    plt.close(fig)
    cell = AffinePermutation.top_cell(3, 6)
    labels = face_labels(PlabicGraph.from_affine(cell), cell)
    assert len(labels) == len(set(labels)) == 10
    assert all(pd.name(label) in text for label in labels)
    assert "123,  126,  156,  234,  345,  456" in text and "10 labels = dimension 9 + 1" in text


def test_trips_shows_one_highlighted_path_in_each_of_four_panels():
    fig = g04_plabic.trips()
    panels = [ax for ax in fig.axes if any(line.get_color() == COBALT for line in ax.lines)]
    text = _all_text(fig)
    plt.close(fig)
    assert len(panels) == 4
    assert all(sum(line.get_color() == COBALT for line in ax.lines) == 1 for ax in panels)
    assert [f"{i} → {j}" in text for i, j in ((1, 3), (2, 4), (3, 1), (4, 2))] == [True] * 4


def test_the_gallery_cells_have_falling_dimensions_and_reduced_graphs():
    cells = g04_plabic._gallery_cells()
    assert [cell.dimension() for cell in cells] == [6, 5, 4, 3, 3, 2]
    assert len(set(cells)) == 6 and cells[4].loops() and cells[5].coloops()
    for cell in cells:
        G = PlabicGraph.from_affine(cell)
        assert G.is_reduced() and G.counts()["faces"] == cell.dimension() + 1
        assert G.affine() == cell


def test_each_boundary_of_the_top_cell_loses_one_consecutive_minor():
    fig = g04_plabic.boundary_poset_slice()
    text = _all_text(fig)
    plt.close(fig)
    zeros = sorted(line for line in text if line.endswith("= 0"))
    assert zeros == ["p12 = 0", "p14 = 0", "p23 = 0", "p34 = 0"]
    assert sum(line.startswith("dimension 3") for line in text) == 4 and "all 6 minors positive" in text
