"""Sweep anomaly detection: the single outlier in [1, 1, 1, 1, 50] and the record handling."""

from __future__ import annotations

import sys

import pytest

from amplituhedron.ai.sweep_anomaly import flag_anomalies, robust_z_scores
from amplituhedron.core.errors import OptionalDependencyError, ValidationError
from amplituhedron.core.status import Status


def test_the_single_outlier_in_1_1_1_1_50_is_flagged():
    result = robust_z_scores([1, 1, 1, 1, 50])
    flagged = [i for i, z in enumerate(result.value) if abs(z) > 3.5]
    assert flagged == [4]
    assert result.value[:4] == [0.0, 0.0, 0.0, 0.0]


def test_the_median_absolute_deviation_rule_is_used_when_it_is_positive():
    result = robust_z_scores([1, 2, 3, 4, 100])
    assert result.provenance.method == "median absolute deviation"
    assert result.value[4] > 3.5
    assert result.status is Status.NUMERIC


def test_constant_values_have_zero_scores():
    result = robust_z_scores([2.0, 2.0, 2.0])
    assert result.value == [0.0, 0.0, 0.0]
    assert result.provenance.method == "constant values"


def test_robust_scores_reject_empty_and_non_finite_input():
    with pytest.raises(ValidationError, match="finite"):
        robust_z_scores([])
    with pytest.raises(ValidationError, match="finite"):
        robust_z_scores([1.0, float("nan")])


def test_flag_anomalies_maps_flags_back_to_record_indices():
    rows = [{"seconds": s} for s in (1.0, 1.1, 0.9, 1.0, 40.0)]
    report = flag_anomalies(rows, "seconds").value
    assert [item["index"] for item in report["flagged"]] == [4]
    assert report["flagged"][0]["value"] == 40.0
    assert report["threshold"] == 3.5
    assert report["method"] == "robust"


def test_records_with_missing_or_non_numeric_fields_are_skipped_and_listed():
    rows = [
        {"seconds": 1.0},
        {"seconds": "slow"},
        {},
        {"seconds": True},
        {"seconds": 1.1},
        {"seconds": 0.9},
        {"seconds": 1.0},
        {"seconds": 60.0},
    ]
    report = flag_anomalies(rows, "seconds").value
    assert report["skipped"] == [1, 2, 3]
    assert report["indices"] == [0, 4, 5, 6, 7]
    assert [item["index"] for item in report["flagged"]] == [7]


def test_the_isolation_forest_flags_an_obvious_outlier_when_scikit_learn_is_installed():
    pytest.importorskip("sklearn")
    rows = [{"x": float(v)} for v in range(1, 31)] + [{"x": 1000.0}]
    report = flag_anomalies(rows, "x", method="isolation_forest", seed=0).value
    assert 30 in [item["index"] for item in report["flagged"]]
    assert report["threshold"] is None
    assert report["method"] == "isolation_forest"


def test_the_isolation_forest_needs_the_optional_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    rows = [{"x": float(v)} for v in range(5)]
    with pytest.raises(OptionalDependencyError, match="ml"):
        flag_anomalies(rows, "x", method="isolation_forest")


def test_an_unknown_method_is_rejected():
    rows = [{"x": float(v)} for v in range(5)]
    with pytest.raises(ValidationError, match="method must be"):
        flag_anomalies(rows, "x", method="magic")


def test_too_few_numeric_values_are_rejected():
    with pytest.raises(ValidationError, match="at least 3"):
        flag_anomalies([{"x": 1.0}, {"x": 2.0}], "x")


def test_a_record_that_is_not_a_mapping_is_rejected():
    with pytest.raises(ValidationError, match="not a mapping"):
        flag_anomalies([{"x": 1.0}, [1.0], {"x": 2.0}, {"x": 3.0}], "x")
