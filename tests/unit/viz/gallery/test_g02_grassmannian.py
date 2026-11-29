"""Tests of the positive Grassmannian figures."""

from __future__ import annotations

from fractions import Fraction

import matplotlib.pyplot as plt
import pytest

from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.positivity import classify
from amplituhedron.viz.gallery import g02_grassmannian

IDS = ["matrix_heatmap", "minor_signs", "moment_curve", "positivity_margin", "minimal_test", "float_vs_exact"]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g02_grassmannian, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g02_grassmannian, id)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g02_grassmannian, IDS, tmp_path)


def test_the_path_to_the_boundary_has_the_minor_it_claims():
    for s in (Fraction(1), Fraction(1, 7), Fraction(0)):
        assert maximal_minors(g02_grassmannian._approach(s))[(3, 4)] == s
    assert classify(g02_grassmannian._approach(Fraction(1, 7))).value == "totally-positive"
    assert classify(g02_grassmannian._approach(0)).value == "totally-nonnegative"


def test_matrix_heatmap_shows_negative_entries_and_only_positive_minors():
    fig = g02_grassmannian.matrix_heatmap()
    heat, bars = fig.axes[0], fig.axes[1]
    values = heat.images[0].get_array()
    heights = [patch.get_height() for patch in bars.patches]
    plt.close(fig)
    assert (values < 0).sum() == 3 and values.shape == (3, 6)
    assert len(heights) == 20 and min(heights) > 0


def test_minor_signs_marks_exactly_the_vanishing_minors():
    fig = g02_grassmannian.minor_signs()
    texts = [text.get_text() for text in fig.axes[0].texts]
    plt.close(fig)
    assert texts.count("+") == 18 and texts.count("0") == 2 and texts.count("−") == 0


def test_minimal_test_title_quotes_the_library_counts():
    fig = g02_grassmannian.minimal_test()
    title = fig.texts[0].get_text()
    plt.close(fig)
    assert "49" in title and "1820" in title and len(fig.axes) == 3


def test_float_error_reaches_one_and_stays_below_it_before():
    fig = g02_grassmannian.float_vs_exact()
    line = fig.axes[0].lines[1]
    errors = list(line.get_ydata())
    plt.close(fig)
    assert errors[0] < 1e-12 and errors[-1] == 1.0 and max(errors) <= 1.0
