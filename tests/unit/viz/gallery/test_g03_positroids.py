"""Tests of the positroid figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest
from matplotlib.patches import Rectangle

from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import count_cells, enumerate_cells, f_vector
from amplituhedron.positroids.necklace import necklace_from_affine
from amplituhedron.viz.gallery import g03_positroids
from amplituhedron.viz.palette import COBALT

IDS = ["cell_counts", "hasse_gr24", "le_diagrams", "chord_diagrams", "necklace", "bridge_ladder"]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g03_positroids, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g03_positroids, id)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g03_positroids, IDS, tmp_path)


def test_cell_counts_draws_the_three_f_vectors_and_their_euler_characteristics():
    fig = g03_positroids.cell_counts()
    heights = [[patch.get_height() for patch in ax.patches] for ax in fig.axes[:3]]
    titles = [ax.get_title(loc="left") for ax in fig.axes[:3]]
    heading = fig.texts[0].get_text()
    plt.close(fig)
    assert heights == [list(f_vector(2, 4)), list(f_vector(2, 5)), list(f_vector(3, 6))]
    assert all(title.endswith("χ = 1") for title in titles)
    assert [str(count_cells(k, n)) in heading for k, n in ((2, 4), (2, 5), (3, 6))] == [True] * 3


def test_hasse_diagram_states_the_computed_counts():
    fig = g03_positroids.hasse_gr24()
    text = _all_text(fig)
    plt.close(fig)
    assert "33 cells, 80 cover relations" in text
    assert list(f_vector(2, 4)) == [6, 12, 10, 4, 1]
    assert "cells by dimension: 6, 12, 10, 4, 1" in text
    assert "Eulerian: yes" in text and "every interval of length 2 is a diamond: yes" in text


def test_le_diagrams_show_one_diagram_per_cell_and_as_many_ones_as_the_dimension():
    fig = g03_positroids.le_diagrams()
    ax = fig.axes[0]
    outlines = [p for p in ax.patches if isinstance(p, Rectangle) and not p.get_fill()]
    filled = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_fill()]
    ones = sum(1 for p in filled if p.get_facecolor()[:3] != (1.0, 1.0, 1.0))
    labels = [text.get_text() for text in ax.texts]
    plt.close(fig)
    cells = enumerate_cells(2, 4)
    assert len(outlines) == len(cells) == 33
    assert ones == sum(cell.dimension() for cell in cells) == labels.count("1")
    assert [f"dimension {d}" in labels for d in range(5)] == [True] * 5


def test_chord_diagrams_pick_a_loop_and_a_coloop_of_the_stated_dimensions():
    fig = g03_positroids.chord_diagrams()
    text = _all_text(fig)
    panels = [ax for ax in fig.axes if ax.patches]
    plt.close(fig)
    assert len(panels) == 4
    assert "f = (3, 4, 5, 6, 7)" in text and "dimension 6 · loops none · coloops none" in text
    assert sum("loops [" in line and line.startswith("dimension 3") for line in text) == 2
    windows = [line for line in text if line.startswith("f = (")]
    for window in windows:
        values = tuple(int(part) for part in window[5:-1].split(", "))
        assert AffinePermutation(values).k == 2


def test_necklace_labels_agree_with_the_library_and_each_step_drops_its_index():
    fig = g03_positroids.necklace()
    text = _all_text(fig)
    arcs = [line for line in fig.axes[0].lines if line.get_color() == COBALT]
    plt.close(fig)
    window = next(line for line in text if "f = (" in line)
    values = tuple(int(part) for part in window.split("(")[1].split(")")[0].split(", "))
    sets = necklace_from_affine(AffinePermutation(values))
    assert len(sets) == 6 and len(arcs) == 6
    for index, members in enumerate(sets, start=1):
        assert f"I{index} = {{{', '.join(str(member) for member in members)}}}" in text
        following = sets[index % 6]
        assert set(members) - set(following) == {index}
        assert f"−{index} +{min(set(following) - set(members))}" in text


def test_bridge_ladder_has_four_bridges_and_a_chain_of_falling_dimensions():
    fig = g03_positroids.bridge_ladder()
    text = _all_text(fig)
    plt.close(fig)
    chain = [line for line in text if line.startswith("dimension ")]
    assert [line.split(":")[0] for line in chain] == [f"dimension {d}" for d in (4, 3, 2, 1, 0)]
    assert chain[0].endswith("f = (3, 4, 5, 6)")
    assert "Bridges in order: (1, 2), (2, 3), (1, 2), (2, 4)." in " ".join(text)
    assert {"α1 + α3", "α2 α3", "α2", "α4"} <= set(text)
