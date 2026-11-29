"""Tests of the canonical form figures and of the helpers they share."""

from __future__ import annotations

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pytest
import sympy

from amplituhedron.core.status import Status
from amplituhedron.forms.adjoint import adjoint_value
from amplituhedron.forms.polytope import canonical_function, independence_check
from amplituhedron.forms.simplex import chart_symbols, simplex_function
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _forms_support as fs
from amplituhedron.viz.gallery import g06_forms
from amplituhedron.viz.gallery._amplituhedron_data import PENTAGON
from amplituhedron.viz.palette import COBALT

IDS = ["form_heatmap", "spurious_poles", "residues", "adjoint_curve", "independence", "positivity_profile"]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g06_forms, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g06_forms, id)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g06_forms, IDS, tmp_path)


def test_the_numpy_functions_agree_with_the_exact_ones_at_the_marked_point():
    point = g06_forms.POINT
    x, y = float(point[1]), float(point[2])
    assert canonical_function(point, PENTAGON) == Fraction(893, 3528)
    assert fs.total()(x, y) == pytest.approx(893 / 3528, rel=1e-12)
    for triangle, function in fs.terms(1):
        assert function(x, y) == pytest.approx(float(simplex_function(point, PENTAGON, triangle)), rel=1e-12)
    assert [triangle for triangle, _ in fs.terms(3)] == [(1, 2, 3), (1, 3, 5), (3, 4, 5)]


def test_the_heat_map_is_positive_inside_and_empty_outside():
    extent, values = fs.heat_map(40)
    assert extent == (0.0, 12.0, 0.0, 10.0) and values.shape == (40, 40)
    assert np.isnan(values[0, 0]) and np.isnan(values[-1, -1])
    assert np.nanmin(values) > 0 and np.isfinite(values[~np.isnan(values)]).all()
    assert list(fs.inside(np.array([[7.0, 4.0], [0.5, 0.5], [20.0, 5.0]]))) == [True, False, False]


def test_residual_points_lie_on_two_edge_lines_and_on_the_adjoint_curve():
    points = fs.residual_points()
    assert len(points) == 5
    for (first, second), (x, y) in points:
        assert not set(first) & set(second), "the two edges share no vertex"
        exact = [1, Fraction(x).limit_denominator(1000), Fraction(y).limit_denominator(1000)]
        assert adjoint_value(exact, PENTAGON) == 0
    field = fs.adjoint_field(np.array([8.0, 7.0]), np.array([-4.0]))
    assert field[0, 0] == pytest.approx(0.0, abs=1e-6) and abs(field[0, 1]) > 1


def test_edge_crossings_of_the_profile_line():
    crossings = fs.edge_crossings(Fraction(5))
    assert crossings == {(1, 2): -1.0, (2, 3): 34.0, (3, 4): 11.6, (4, 5): 13.5, (1, 5): 1.0}
    assert (2, 3) in fs.edge_crossings(Fraction(1, 2)) and len(fs.edge_crossings(Fraction(0))) == 5


def test_triangle_residues_are_interval_forms_with_leading_residues_of_both_signs():
    structure = fs.triangle_residues()
    assert [case["edge"] for case in structure] == [(1, 2), (1, 3), (2, 3)]
    assert [case["form"] for case in structure] == [
        "dy₁ / (y₁ (y₁ − 1))",
        "−dy₂ / (y₂ (y₂ − 1))",
        "−dy₁ / (y₁ (y₁ − 1))",
    ]
    leading = [value for case in structure for value in case["leading"].values()]
    assert sorted(leading) == [-1, -1, -1, 1, 1, 1]
    for vertex in (1, 2, 3):
        signs = [case["leading"][vertex] for case in structure if vertex in case["leading"]]
        assert sorted(signs) == [-1, 1], "the two residues at a corner have opposite signs"


def test_pretty_clip_and_name_helpers():
    y1, y2 = chart_symbols(2)
    assert fs.pretty(1 / (y1 * (1 - y1))) == "−1/(y₁ (y₁ − 1))"
    assert fs.pretty(sympy.Integer(3) * y2**2) == "3 y₂²"
    assert fs.name((1, 3, 4)) == "(1, 3, 4)"
    clipped = fs.clip(np.array([0.5, -3.0, 2.0, 9.0]), 2.5)
    assert clipped[0] == 0.5 and np.isnan(clipped[1]) and clipped[2] == 2.0 and np.isnan(clipped[3])


def test_vertical_marks_and_legend_row_draw_what_they_are_given():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="a")
    cv.vertical_marks(ax, [(0.7, "second"), (0.2, "first")], stagger=0.1)
    cv.legend_row(ax, 1)
    names = [text.get_text() for text in ax.texts]
    heights = [text.get_position()[1] for text in ax.texts]
    legend = ax.get_legend()
    plt.close(fig)
    assert names == ["first", "second"] and heights[1] == pytest.approx(heights[0] + 0.1)
    assert legend is not None and not legend.get_frame_on()


def test_form_heatmap_quotes_the_exact_value_and_draws_one_image():
    fig = g06_forms.form_heatmap()
    images = [image for ax in fig.axes for image in ax.images]
    text = _all_text(fig)
    plt.close(fig)
    assert len(images) == 1 and "the function equals 893/3528, exactly" in text
    assert "positive at every point inside: yes" in text


def test_spurious_poles_names_the_two_chords_and_plots_four_curves():
    fig = g06_forms.spurious_poles()
    plot = next(ax for ax in fig.axes if ax.get_legend() is not None)
    labels = [text.get_text() for text in plot.get_legend().get_texts()]
    total = next(line for line in plot.lines if line.get_label() == "the sum")
    title = fig.texts[0].get_text()
    plt.close(fig)
    assert labels == ["triangle (1, 2, 3)", "triangle (1, 3, 4)", "triangle (1, 4, 5)", "the sum"]
    assert "(1, 3) and (1, 4)" in title and total.get_color() == COBALT
    assert not np.isnan(total.get_ydata()[200:-200]).any(), "the sum has no gap between the chords"
    assert [t.get_text() for t in plot.texts] == ["chord (1, 3)", "chord (1, 4)"]


def test_residues_shows_six_signs_and_three_forms():
    fig = g06_forms.residues()
    text = _all_text(fig)
    plt.close(fig)
    assert text.count("+1") == 3 and text.count("−1") == 3
    assert "3 leading residues are +1 and 3 are −1." in text
    assert "edge (1, 3):   −dy₂ / (y₂ (y₂ − 1))" in text


def test_adjoint_curve_marks_five_points_and_reports_the_exact_check():
    fig = g06_forms.adjoint_curve()
    text = _all_text(fig)
    plt.close(fig)
    assert sum("∩" in line for line in text) == 5
    assert "degree 2 = n − 3 for n = 5" in text
    assert "zero at all 5 residual points: yes (exact)" in text


def test_independence_bars_end_at_the_common_exact_sum():
    fig = g06_forms.independence()
    panels = [ax for ax in fig.axes if len(ax.patches) == 3]
    ends = [ax.patches[-1].get_x() + ax.patches[-1].get_width() for ax in panels]
    text = _all_text(fig)
    plt.close(fig)
    report = independence_check(g06_forms.POINT, PENTAGON)
    assert report.status is Status.EXACT and report.value["independent"]
    assert len(panels) == 2 and ends == pytest.approx([893 / 3528] * 2)
    assert text.count("sum = 893/3528") == 2 and "(1, 3, 5)   338/735" in text
    assert "(1, 4, 5)   −75/392" in text


def test_positivity_profile_is_positive_inside_and_names_four_poles():
    fig = g06_forms.positivity_profile()
    plot = next(ax for ax in fig.axes if ax.get_yscale() == "symlog")
    marks = [text.get_text() for text in plot.texts]
    curve = plot.lines[0]
    xs, ys = curve.get_xdata(), curve.get_ydata()
    text = _all_text(fig)
    plt.close(fig)
    assert marks[:4] == ["line (1, 2)", "edge (1, 5)", "edge (3, 4)", "line (4, 5)"]
    inner = (xs > 1.1) & (xs < 11.5)
    assert np.nanmin(ys[inner]) > 0 and np.nanmax(ys[(xs > 11.7) & (xs < 13.4)]) < 0
    assert "positive on the whole inner stretch: yes" in text
