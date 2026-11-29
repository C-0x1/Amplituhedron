"""Tests of the amplitude figures and of the data they draw."""

from __future__ import annotations

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pytest

from amplituhedron.core.status import Status
from amplituhedron.physics.dual_coordinates import hexagon_cross_ratios
from amplituhedron.physics.momentum_twistors import positive_twistors
from amplituhedron.tree.external_data import is_positive_data
from amplituhedron.viz.gallery import _physics_data as data
from amplituhedron.viz.gallery import g07_physics

IDS = ["twistors", "pt_vs_bg", "soft_limit", "cross_ratios", "r_invariants", "one_loop_slice"]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g07_physics, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g07_physics, id, projected=id == "twistors")


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g07_physics, IDS, tmp_path)


def test_all_seventy_brackets_of_eight_positive_twistors_are_positive():
    Z, brackets = data.twistor_brackets(8)
    assert len(Z) == 8 and len(brackets) == 70
    assert min(brackets) == 12 and max(brackets) == 2100 and is_positive_data(Z)


def test_both_methods_give_the_same_exact_mhv_amplitude():
    rows = data.mhv_comparison(ns=(4, 5, 6), seeds=3)
    assert len(rows) == 9 and [n for n, _, _ in rows] == [4] * 3 + [5] * 3 + [6] * 3
    assert all(isinstance(recursion, Fraction) and recursion == formula for _, recursion, formula in rows)
    assert len({formula for _, _, formula in rows}) == 9, "different seeds give different kinematics"


def test_soft_errors_fall_by_a_fixed_factor_per_decade():
    scales, errors, status = data.soft_errors(seeds=(0, 1))
    assert status is Status.NUMERIC and scales[0] == Fraction(1, 10) and len(scales) == 6
    for values in errors.values():
        assert all(later < earlier for earlier, later in zip(values, values[1:], strict=False))
        assert float(values[-2] / values[-1]) == pytest.approx(100.0, rel=1e-3)


def test_cross_ratios_do_not_depend_on_the_basis_and_stay_below_one():
    cloud = data.cross_ratio_cloud()
    assert cloud is data.cross_ratio_cloud() and cloud.shape == (600, 3)
    assert ((cloud > 0) & (cloud < 1)).all() and (cloud.sum(axis=1) < 1).all()
    Z = positive_twistors(6)
    moved = [
        [sum(a * b for a, b in zip(row, column, strict=True)) for column in zip(*data.PASCAL, strict=True)]
        for row in Z
    ]
    assert (
        hexagon_cross_ratios(moved)
        == hexagon_cross_ratios(Z)
        == (Fraction(1, 9), Fraction(1, 9), Fraction(5, 9))
    )


def test_r_invariant_terms_differ_between_reference_labels_but_not_their_sum():
    first, tree = data.r_terms(0)
    second, same_tree = data.r_terms(1)
    assert tree == same_tree and tree > 0
    assert [labels for labels, _ in first][:2] == [(1, 2, 3, 4, 5), (1, 2, 3, 5, 6)]
    assert [labels for labels, _ in second][-1] == (2, 5, 6, 7, 1)
    assert sum(term for _, term in first) == sum(term for _, term in second) == tree
    assert {term for _, term in first} != {term for _, term in second}
    assert any(term < 0 for _, term in first), "single terms can be negative inside"


def test_the_loop_slice_is_positive_inside_and_contains_its_three_anchor_lines():
    slice_ = data.loop_slice()
    values, inside = slice_["values"], slice_["inside"]
    assert slice_ is data.loop_slice() and values.shape == inside.shape == (37, 72)
    assert np.isnan(values[~inside]).all() and (values[inside] > 0).all() and 0.2 < inside.mean() < 0.6
    left, right, bottom, top = slice_["window"]
    for s, t in slice_["anchors"]:
        column = int((s - left) / (right - left) * 72)
        row = int((t - bottom) / (top - bottom) * 37)
        assert inside[row, column]


def test_twistors_shows_two_panels_of_eight_points():
    fig = g07_physics.twistors()
    clouds = [len(ax.collections[0].get_offsets()) for ax in fig.axes if ax.collections]
    title = fig.texts[0].get_text()
    plt.close(fig)
    assert clouds == [8, 8] and "all 70 four-brackets" in title


def test_pt_vs_bg_puts_forty_points_on_the_diagonal():
    fig = g07_physics.pt_vs_bg()
    plot = next(ax for ax in fig.axes if ax.get_legend() is not None)
    points = np.vstack([np.asarray(collection.get_offsets()) for collection in plot.collections])
    labels = [text.get_text() for text in plot.get_legend().get_texts()]
    text = _all_text(fig)
    plt.close(fig)
    assert points.shape == (40, 2) and np.allclose(points[:, 0], points[:, 1], rtol=1e-12)
    assert labels == [f"n = {n}" for n in range(4, 9)] and text.count("n = 8:   8 of 8") == 1
    assert fig.texts[0].get_text().startswith("40 kinematic points, 40 exact agreements")


def test_soft_limit_reports_slope_two_and_a_hundredfold_gain():
    fig = g07_physics.soft_limit()
    text = _all_text(fig)
    plt.close(fig)
    assert "100 times more accurate" in fig.texts[0].get_text()
    assert sum(line.endswith("2.000") for line in text) == 3 and "guide: t²" in text
    assert "status of the convergence: numeric" in text


def test_cross_ratios_title_counts_the_sample():
    fig = g07_physics.cross_ratios()
    text = _all_text(fig)
    plt.close(fig)
    assert fig.texts[0].get_text().startswith("In 600 of 600")
    assert "all three in (0, 1): yes" in text and "status: numeric (a finite sample)" in text


def test_r_invariants_bars_end_at_the_tree_in_both_panels():
    fig = g07_physics.r_invariants()
    panels = [ax for ax in fig.axes if len(ax.patches) == 6]
    ends = [ax.patches[-1].get_x() + ax.patches[-1].get_width() for ax in panels]
    names = [[tick.get_text() for tick in ax.get_yticklabels()] for ax in panels]
    text = _all_text(fig)
    plt.close(fig)
    assert len(panels) == 2 and ends == pytest.approx([1.0, 1.0])
    assert names[0][-1] == "[1, 2, 3, 4, 5]" and names[1][0] == "[2, 5, 6, 7, 1]"
    assert "+1.3965" in text and "−6.1300" in text and any("exactly: yes" in line for line in text)


def test_one_loop_slice_reports_positivity_on_its_grid():
    fig = g07_physics.one_loop_slice()
    image = next(ax for ax in fig.axes if ax.images).images[0]
    shown = np.ma.filled(image.get_array(), np.nan)
    title = fig.texts[0].get_text()
    plt.close(fig)
    inside = int(data.loop_slice()["inside"].sum())
    assert int(np.isfinite(shown).sum()) == inside and title.startswith(f"{inside} lines inside")
    assert title.endswith("positive at every one")
