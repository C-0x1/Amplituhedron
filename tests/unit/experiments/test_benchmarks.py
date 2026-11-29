"""Regression baselines: recording, checking, the built-in suite and the Markdown report."""

from __future__ import annotations

from fractions import Fraction

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments import benchmarks
from amplituhedron.experiments.benchmarks import (
    check_baseline,
    record_baseline,
    register_benchmark,
    run_regression_suite,
    write_report,
)


def test_exact_baseline_detects_a_changed_value(tmp_path):
    record_baseline("answer", Fraction(3, 7), directory=tmp_path)
    same = check_baseline("answer", Fraction(3, 7), directory=tmp_path)
    assert same["passed"] is True and same["kind"] == "exact"
    changed = check_baseline("answer", Fraction(3, 8), directory=tmp_path)
    assert changed["passed"] is False
    assert changed["expected"] == Fraction(3, 7) and changed["actual"] == Fraction(3, 8)


def test_missing_baseline_is_reported_not_failed(tmp_path):
    result = check_baseline("never_recorded", 1, directory=tmp_path)
    assert result["passed"] is None and result["reason"] == "no stored baseline"


def test_numeric_baseline_uses_a_relative_tolerance(tmp_path):
    record_baseline("ratio", 1000.0, kind="numeric", tolerance=1e-3, directory=tmp_path)
    assert check_baseline("ratio", 1000.5, directory=tmp_path)["passed"] is True
    assert check_baseline("ratio", 1002.0, directory=tmp_path)["passed"] is False


def test_timing_baseline_only_warns(tmp_path):
    record_baseline("speed", 0.1, kind="timing", tolerance=1.0, directory=tmp_path)
    fast = check_baseline("speed", 0.05, directory=tmp_path)
    assert fast["passed"] is True and fast["warning"] is None
    slow = check_baseline("speed", 10.0, directory=tmp_path)
    assert slow["passed"] is True and "more than 2 x the baseline" in slow["warning"]


def test_record_baseline_validates_its_inputs(tmp_path):
    with pytest.raises(ValidationError, match="letters, digits"):
        record_baseline("../escape", 1, directory=tmp_path)
    with pytest.raises(ValidationError, match="letters, digits"):
        record_baseline("", 1, directory=tmp_path)
    with pytest.raises(ValidationError, match="kind must be one of"):
        record_baseline("ok", 1, kind="fuzzy", directory=tmp_path)
    with pytest.raises(ValidationError, match="non-negative"):
        record_baseline("ok", 1, tolerance=-1, directory=tmp_path)


def test_record_baseline_writes_a_json_file_that_can_be_replaced(tmp_path):
    path = record_baseline("stored", [1, 2, 3], directory=tmp_path)
    assert path == tmp_path / "stored.json" and path.is_file()
    record_baseline("stored", [4, 5], directory=tmp_path)
    assert check_baseline("stored", [4, 5], directory=tmp_path)["passed"] is True


def test_suite_passes_its_built_in_physics_checks(tmp_path):
    result = run_regression_suite(directory=tmp_path)
    report = result.value
    assert report["passed"] is True and report["failed"] == []
    assert "physics_f_vector_G24" in report["names"]
    assert len(report["unrecorded"]) == len(report["names"])
    assert result.status.value == "numeric"  # a timing benchmark ran


def test_suite_flags_a_stored_baseline_that_no_longer_matches(tmp_path):
    record_baseline("physics_f_vector_G24", [1, 2, 3], directory=tmp_path)
    report = run_regression_suite(directory=tmp_path).value
    assert report["passed"] is False and report["failed"] == ["physics_f_vector_G24"]


def test_suite_reports_a_benchmark_that_raises(tmp_path):
    def broken():
        raise ValueError("deliberate")

    register_benchmark("test_broken", broken, description="raises")
    try:
        report = run_regression_suite(directory=tmp_path).value
        row = next(r for r in report["results"] if r["name"] == "test_broken")
        assert row["passed"] is False and row["reason"] == "deliberate"
        assert "test_broken" in report["failed"]
    finally:
        benchmarks._BENCHMARKS.pop("test_broken")


def test_register_benchmark_refuses_duplicates_and_bad_kinds():
    register_benchmark("test_once", lambda: 1)
    try:
        with pytest.raises(ValidationError, match="already registered"):
            register_benchmark("test_once", lambda: 2)
        with pytest.raises(ValidationError, match="kind must be one of"):
            register_benchmark("test_kind", lambda: 2, kind="fuzzy")
        with pytest.raises(ValidationError, match="letters, digits"):
            register_benchmark("bad name", lambda: 2)
    finally:
        benchmarks._BENCHMARKS.pop("test_once")


def test_timing_benchmark_is_recorded_and_checked_as_timing(tmp_path):
    record_baseline("timing_cell_census_G26", 1e-9, kind="timing", tolerance=2.0, directory=tmp_path)
    report = run_regression_suite(directory=tmp_path).value
    row = next(r for r in report["results"] if r["name"] == "timing_cell_census_G26")
    assert row["passed"] is True
    assert row["kind"] == "timing"
    assert any("timing_cell_census_G26" in w for w in report["warnings"])


def test_write_report_lists_every_benchmark(tmp_path):
    out = write_report(tmp_path / "reports" / "regression.md", directory=tmp_path)
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Regression report")
    assert "| physics_canonical_polytope |" in text and "unrecorded" in text
    assert text.count("\n|") >= len(benchmarks._BENCHMARKS) + 2


def test_unregister_benchmark_removes_it_and_ignores_unknown_names():
    benchmarks.register_benchmark("test_temporary_bench", lambda: 7, description="temporary")
    assert (
        "test_temporary_bench" in benchmarks.run_regression_suite(directory="/nonexistent-dir").value["names"]
    )
    benchmarks.unregister_benchmark("test_temporary_bench")
    assert (
        "test_temporary_bench"
        not in benchmarks.run_regression_suite(directory="/nonexistent-dir").value["names"]
    )
    benchmarks.unregister_benchmark("test_temporary_bench")
