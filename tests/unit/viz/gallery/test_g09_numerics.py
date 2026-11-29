"""Tests of the numerics figures and of the data they draw (timings are checked for shape, not value)."""

from __future__ import annotations

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pytest

from amplituhedron.core.exact_linalg import det
from amplituhedron.viz.gallery import _numerics_data as data
from amplituhedron.viz.gallery import g09_numerics

IDS = ["precision_sweep", "conditioning", "scaling", "crossval", "parallel", "certification"]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g09_numerics, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g09_numerics, id)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g09_numerics, IDS, tmp_path)


def test_hilbert_matrices_and_their_integer_multiples():
    assert data.hilbert(2) == [[1, Fraction(1, 2)], [Fraction(1, 2), Fraction(1, 3)]]
    assert det(data.hilbert(3)) == Fraction(1, 2160)
    scaled = data.integer_hilbert(3)
    assert scaled == [[60, 30, 20], [30, 20, 15], [20, 15, 12]] and det(scaled) == 60**3 * Fraction(1, 2160)


def test_precision_rows_lose_more_digits_for_larger_matrices():
    rows = data.precision_rows(sizes=(6, 10))
    assert sorted(rows) == [6, 10] and [row["digits"] for row in rows[6]] == list(data.DIGITS)
    for n in rows:
        errors = [float(row["rel_error"]) for row in rows[n]]
        assert errors[-1] < 1e-45 and all(b <= a for a, b in zip(errors, errors[1:], strict=False))
    assert float(rows[10][2]["rel_error"]) > 1e3 * float(rows[6][2]["rel_error"])


def test_condition_numbers_grow_by_a_steady_factor_and_pass_the_float_limit_at_twelve():
    numbers = data.condition_numbers()
    ratios = [numbers[n + 1] / numbers[n] for n in range(2, 14)]
    assert all(25 < ratio < 36 for ratio in ratios)
    assert numbers[11] < 1 / data.EPSILON < numbers[12]
    assert numbers[12] == pytest.approx(1.713e16, rel=1e-3), "the value is right beyond double precision"


def test_minors_scaling_fits_the_exponent_of_the_count_exactly_and_the_time_roughly():
    study = data.minors_scaling(sizes=(8, 12, 16))
    assert study["counts"] == [56, 220, 560] and len(study["seconds"]) == 3
    assert study["count_exponent"] == pytest.approx(
        np.polyfit(np.log([8, 12, 16]), np.log([56, 220, 560]), 1)[0]
    )
    assert all(seconds > 0 for seconds in study["seconds"]) and np.isfinite(study["exponent"])


def test_determinant_methods_agree_until_double_precision_fails():
    table = data.determinant_methods(sizes=(4, 5, 10))
    assert table[4]["agree"] and table[5]["agree"] and not table[10]["agree"]
    assert {pair[1] for pair in table[10]["disagreements"]} == {"numpy"}
    for n in table:
        deviation = table[n]["deviation"]
        assert deviation["exact_fraction"] == deviation["bareiss"] == 0.0
        assert deviation["mpmath"] < 1e-30 < deviation["numpy"]
        assert set(table[n]["seconds"]) == {"exact_fraction", "bareiss", "mpmath", "numpy"}
    assert table[10]["deviation"]["numpy"] > data.TOLERANCE > table[5]["deviation"]["numpy"]


def test_the_seeded_task_is_a_function_of_its_seed():
    first, again, other = data.seeded_task(2, 7), data.seeded_task(2, 7), data.seeded_task(2, 8)
    assert first == again != other and Fraction(first) > 0


def test_the_parallel_sweep_reproduces_the_serial_results():
    sweep = data.parallel_sweep(task_counts=(2, 4), size=1)
    assert sweep["workers"] >= 2 and [row["tasks"] for row in sweep["rows"]] == [2, 4]
    assert all(row["equal"] and row["serial"] > 0 and row["parallel"] > 0 for row in sweep["rows"])


def test_certification_never_claims_more_as_the_uncertainty_grows():
    outcome = data.certification_outcomes(count=12)
    certified = outcome["certified"]
    assert outcome["exact_positive"] == outcome["count"] == 12 and certified[0] == 12 and certified[-1] == 0
    assert all(later <= earlier for earlier, later in zip(certified, certified[1:], strict=False))
    assert outcome["statuses"] == ["certified", "numeric"] and len(outcome["errors"]) == len(certified)


def test_power_writes_a_superscript_exponent():
    assert g09_numerics._power(1e-4) == "10⁻⁴" and g09_numerics._power(1e-10) == "10⁻¹⁰"
    assert g09_numerics._power(100.0) == "10²"


def test_precision_sweep_labels_four_sizes_and_the_digits_lost():
    fig = g09_numerics.precision_sweep()
    text = _all_text(fig)
    plt.close(fig)
    assert [f"n = {n}" in text for n in (6, 8, 10, 12)] == [True] * 4
    assert "12 × 12 Hilbert matrix loses 14 digits" in fig.texts[0].get_text()
    assert "double precision" in text


def test_conditioning_title_reports_the_growth_and_the_crossing():
    fig = g09_numerics.conditioning()
    title = fig.texts[0].get_text()
    plot = next(ax for ax in fig.axes if ax.lines)
    plt.close(fig)
    assert "by 32" in title and title.endswith("n = 12") and plot.get_yscale() == "log"
    assert len(plot.lines[0].get_xdata()) == 13


def test_scaling_draws_the_measurement_and_the_rescaled_count():
    fig = g09_numerics.scaling()
    plot = next(ax for ax in fig.axes if len(ax.lines) == 2)
    count, measured = (line.get_ydata() for line in plot.lines)
    text = _all_text(fig)
    plt.close(fig)
    assert len(measured) == 7 and count[-1] == pytest.approx(measured[-1])
    assert "number of minors:   3.26" in text and any("vary between runs" in line for line in text)


def test_crossval_names_double_precision_and_the_first_failing_size():
    fig = g09_numerics.crossval()
    title = fig.texts[0].get_text()
    legend = next(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)
    labels = [text.get_text() for text in legend.get_texts()]
    text = _all_text(fig)
    plt.close(fig)
    start, size = title.rsplit(" = ", 1)
    assert start.endswith("double precision leaves the tolerance from n") and int(size) in (6, 7, 8)
    assert labels == ["exact_fraction", "bareiss", "mpmath", "numpy"]
    assert any("exact_fraction, bareiss" in line for line in text)


def test_parallel_reports_equal_results_for_every_sweep():
    fig = g09_numerics.parallel()
    title = fig.texts[0].get_text()
    bars = next(ax for ax in fig.axes if len(ax.patches) == 8)
    plt.close(fig)
    assert "4 of 4 parallel sweeps equal the serial sweep exactly" in title
    assert all(patch.get_height() > 0 for patch in bars.patches)


def test_certification_stacks_certified_and_undecided_to_the_sample_size():
    fig = g09_numerics.certification()
    bars = next(ax for ax in fig.axes if len(ax.patches) == 20)
    heights = [patch.get_height() for patch in bars.patches]
    title = fig.texts[0].get_text()
    plt.close(fig)
    assert [a + b for a, b in zip(heights[:10], heights[10:], strict=True)] == [40] * 10
    assert heights[0] == 40 and heights[9] == 0 and title.startswith("From an entry error of 10⁻⁴")
