"""Tests of the amplituhedron figures and of the data they draw."""

from __future__ import annotations

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from amplituhedron.core.status import Status
from amplituhedron.tree.external_data import is_positive_data
from amplituhedron.viz.gallery import _amplituhedron_data as data
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import g05_amplituhedron
from amplituhedron.viz.palette import CATEGORICAL_LIGHT, COBALT, VERMILION

IDS = ["polygon_fan", "cyclic_polytope", "sign_flips", "cloud_projection", "degeneration", "kermit_coverage"]
PROJECTED = {"cyclic_polytope", "cloud_projection", "kermit_coverage"}


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g05_amplituhedron, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g05_amplituhedron, id, projected=id in PROJECTED)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g05_amplituhedron, IDS, tmp_path)


def test_the_pentagon_is_positive_and_both_fans_have_the_same_area():
    assert is_positive_data(data.PENTAGON)
    first, third = data.fan_areas(1), data.fan_areas(3)
    assert [triangle for triangle, _ in first] == [(1, 2, 3), (1, 3, 4), (1, 4, 5)]
    assert [area for _, area in first] == [14, 28, 30]
    assert sum(area for _, area in first) == sum(area for _, area in third) == Fraction(72)


def test_the_two_flip_cases_are_theorems_with_two_flips_and_one_flip():
    (inside_name, inside), (outside_name, outside) = data.flip_cases()
    assert (inside_name, outside_name) == ("inside", "outside")
    assert inside.status is Status.THEOREM and outside.status is Status.THEOREM
    assert inside.value["inside"] and inside.value["var"] == 2 == inside.value["required_flips"]
    assert not outside.value["inside"] and outside.value["var"] == 1
    assert len(outside.value["nonpositive_boundary_brackets"]) > 0


def test_only_one_bracket_vanishes_in_the_collinear_family_and_it_is_linear():
    ts, report = data.collinear_family()
    assert report.status is Status.NUMERIC and report.value["positive_along_family"]
    assert report.value["orders"] == {(1, 2): 0, (2, 3): 1, (3, 4): 0, (4, 5): 0, (5, 1): 0}
    values = report.value["brackets"][(2, 3)]
    assert all(value == values[0] * t for value, t in zip(values, ts, strict=True))
    assert all(value < 0 for value in report.value["brackets"][(5, 1)])


def test_every_sampled_point_lies_in_exactly_one_kermit_cell():
    cloud = data.cloud()
    assert cloud is data.cloud(), "the cloud is computed once"
    assert cloud["coords"].shape == (data.CLOUD_SIZE, 4) and len(cloud["cells"]) == 6
    assert all(len(found) == 1 for found in cloud["located"])
    assert {found[0] for found in cloud["located"]} == set(cloud["cells"])


def test_spread_separates_overlapping_labels_and_leaves_distant_ones():
    moved = cv.spread([np.array([0.0, 0.0]), np.array([0.1, 0.02]), np.array([2.0, 0.0])])
    assert abs(moved[0][1] - moved[1][1]) >= 0.13 and moved[2] == (2.0, 0.0)
    assert [x for x, _ in moved] == [0.0, 0.1, 2.0]


def test_polygon_fan_writes_the_exact_areas():
    fig = g05_amplituhedron.polygon_fan()
    text = _all_text(fig)
    plt.close(fig)
    assert "14 + 28 + 30 = 72" in text and "14 + 39 + 19 = 72" in text
    assert "(1, 3, 4)\narea 28" in text and "3 triangles" in fig.texts[0].get_text()


def test_cyclic_polytope_draws_the_gale_facets_and_counts_the_faces():
    fig = g05_amplituhedron.cyclic_polytope()
    solid = next(ax for ax in fig.axes if ax.name == "3d")
    text = _all_text(fig)
    plt.close(fig)
    assert isinstance(solid.collections[0], Poly3DCollection)
    assert [str(label) in [t.get_text() for t in solid.texts] for label in range(1, 7)] == [True] * 6
    assert "6 vertices, 12 edges, 8 facets" in text and "Euler characteristic 2" in text
    assert "(1, 2, 3),  (1, 3, 4),  (1, 4, 5)" in text and "(1, 2, 6),  (1, 5, 6)" in text


def test_sign_flips_marks_two_changes_inside_and_one_outside():
    fig = g05_amplituhedron.sign_flips()
    panels = [ax for ax in fig.axes if ax.patches]
    marks = [sum(line.get_linestyle() != "-" for line in ax.lines) for ax in panels]
    colours = [[patch.get_facecolor() for patch in ax.patches] for ax in panels]
    text = _all_text(fig)
    plt.close(fig)
    assert marks == [2, 1] and all(len(bars) == 5 for bars in colours)
    signs = [value > 0 for value in data.flip_cases()[0][1].value["flip_sequence"]]
    assert colours[0] == [to_rgba(COBALT if positive else VERMILION) for positive in signs]
    assert "sign flips: 2 = k = 2 · status: theorem" in text
    assert "sign flips: 1 ≠ k = 2 · status: theorem" in text


def test_cloud_projection_shows_all_points_twice_with_different_shadows():
    fig = g05_amplituhedron.cloud_projection()
    clouds = [ax.collections[0].get_offsets() for ax in fig.axes if ax.collections]
    plt.close(fig)
    assert [len(cloud) for cloud in clouds] == [600, 600]
    assert not np.allclose(clouds[0], clouds[1])


def test_degeneration_draws_five_lines_and_one_of_them_in_the_accent_colour():
    fig = g05_amplituhedron.degeneration()
    plot = next(ax for ax in fig.axes if ax.lines)
    colours = [line.get_color() for line in plot.lines]
    slope = next(line for line in plot.lines if line.get_color() == COBALT)
    xs, ys = slope.get_xdata(), slope.get_ydata()
    text = _all_text(fig)
    plt.close(fig)
    assert len(colours) == 5 and colours.count(COBALT) == 1
    assert np.allclose(ys / xs, ys[0] / xs[0])
    assert "⟨Y 2 3⟩:   order 1" in text and "status of the orders: numeric" in text


def test_kermit_coverage_uses_one_colour_and_one_label_for_each_cell():
    fig = g05_amplituhedron.kermit_coverage()
    scatter = next(ax for ax in fig.axes if len(ax.collections) == 6)
    bars = next(ax for ax in fig.axes if len(ax.patches) == 6)
    sizes = [len(collection.get_offsets()) for collection in scatter.collections]
    labels = [text.get_text() for text in scatter.texts]
    widths = [int(patch.get_width()) for patch in bars.patches]
    faces = [patch.get_facecolor() for patch in bars.patches]
    title = fig.texts[0].get_text()
    plt.close(fig)
    assert sum(sizes) == 600 and sizes == widths and min(sizes) > 0
    assert labels == ["(2, 3)", "(2, 4)", "(2, 5)", "(3, 4)", "(3, 5)", "(4, 5)"]
    assert title.startswith("600 of 600")
    assert faces == [to_rgba(colour) for colour in CATEGORICAL_LIGHT[:6]]
