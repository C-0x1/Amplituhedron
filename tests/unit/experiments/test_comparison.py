"""Comparison of registered algorithms: time, memory and error, scaling tables and Markdown output."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.comparison import compare_algorithms, comparison_table, scaling_comparison
from amplituhedron.numerical.crossval import methods, register_method, unregister_method

MATRIX = [[2, 1, 0], [1, 3, 1], [0, 1, 4]]


def test_compare_algorithms_lists_every_method_with_a_time():
    rows = compare_algorithms("det", (MATRIX,))
    assert [row["method"] for row in rows] == list(methods("det"))
    assert all(row["time_seconds"] >= 0 for row in rows)
    assert all(row["peak_bytes"] >= 0 for row in rows)
    assert all(row["error"] is not None and row["error"] < 1e-9 for row in rows)
    exact = {row["method"]: row["exact"] for row in rows}
    assert exact["exact_fraction"] is True and exact["numpy"] is False


def test_metrics_select_the_columns_that_are_reported():
    rows = compare_algorithms("det", (MATRIX,), metrics=("time",))
    assert all("time_seconds" in row and "peak_bytes" not in row and "error" not in row for row in rows)
    with pytest.raises(ValidationError, match="unknown metrics"):
        compare_algorithms("det", (MATRIX,), metrics=("time", "colour"))


def test_failing_method_is_listed_with_its_failure():
    def picky(M):
        raise ValueError("this method only takes square matrices")

    register_method("test_task", "picky", picky)
    register_method("test_task", "exact_reference", lambda M: 7)
    try:
        rows = {row["method"]: row for row in compare_algorithms("test_task", ([[1]],))}
        assert rows["picky"]["failure"].startswith("ValueError")
        assert rows["picky"]["value"] is None and rows["picky"]["error"] is None
        assert rows["exact_reference"]["error"] == 0.0
    finally:
        unregister_method("test_task", "picky")
        unregister_method("test_task", "exact_reference")


def test_error_is_measured_against_the_first_exact_method():
    register_method("test_task", "approximate", lambda M: 7.25, exact=False)
    register_method("test_task", "exact_answer", lambda M: 7, exact=True)
    try:
        rows = {row["method"]: row for row in compare_algorithms("test_task", ([[1]],))}
        assert rows["exact_answer"]["error"] == 0.0
        assert rows["approximate"]["error"] == pytest.approx(0.25)
    finally:
        unregister_method("test_task", "approximate")
        unregister_method("test_task", "exact_answer")


def test_scaling_comparison_has_one_row_per_method_and_size():
    rows = scaling_comparison("det", [2, 3])
    assert len(rows) == 2 * len(methods("det"))
    assert {row["size"] for row in rows} == {2, 3}
    assert all(row["time_seconds"] >= 0 and row["peak_bytes"] >= 0 for row in rows)
    assert all(row["failure"] is None for row in rows)


def test_scaling_comparison_uses_given_inputs_and_refuses_unknown_tasks():
    register_method("test_task", "square_size", lambda M: len(M))
    try:
        rows = scaling_comparison("test_task", [2, 4], make_inputs=lambda n: ([[0] * n for _ in range(n)],))
        assert [row["size"] for row in rows] == [2, 4]
    finally:
        unregister_method("test_task", "square_size")
    with pytest.raises(ValidationError, match="needs make_inputs"):
        scaling_comparison("cell_of_matrix", [2])
    with pytest.raises(ValidationError, match="positive integers"):
        scaling_comparison("det", [0])


def test_comparison_table_is_markdown_with_columns_in_order():
    rows = [{"method": "a", "time_seconds": 0.00123456}, {"method": "b|c", "error": None, "exact": True}]
    text = comparison_table(rows)
    lines = text.splitlines()
    assert lines[0] == "| method | time_seconds | error | exact |"
    assert lines[1] == "| --- | --- | --- | --- |"
    assert lines[2] == "| a | 0.001235 | - | - |"
    assert lines[3] == "| b\\|c | - | - | True |"
    assert comparison_table([]) == "_no rows_"
