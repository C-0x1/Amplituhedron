"""Regression triage: the comparison is computed, and a model may only summarise it."""

from __future__ import annotations

from fractions import Fraction

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.triage import TIMING_THRESHOLD, TRIAGE_PROMPT, triage_regression
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.experiments.benchmarks import run_regression_suite


def _report(*entries: dict) -> dict:
    return {"results": list(entries)}


def _exact(name: str, value) -> dict:
    return {"name": name, "kind": "exact", "actual": value}


def _timing(name: str, seconds: float) -> dict:
    return {"name": name, "kind": "timing", "actual": seconds}


def test_a_changed_exact_value_is_an_error():
    result = triage_regression(
        _report(_exact("f_vector", [1, 4, 10])), _report(_exact("f_vector", [1, 4, 11]))
    )
    assert result.data["errors"] == [
        {
            "name": "f_vector",
            "before": "[1, 4, 10]",
            "after": "[1, 4, 11]",
            "reason": "the exact value changed",
        }
    ]
    assert result.data["performance"] == []
    assert "**Errors**" in result.text
    assert result.label is Label.VERIFIED
    assert result.feature == "AI51"


def test_equal_exact_fractions_are_not_an_error():
    before = _report(_exact("form", Fraction(1, 3)))
    after = _report(_exact("form", Fraction(2, 6)))
    result = triage_regression(before, after)
    assert not any(result.data.values())
    assert result.text.startswith("The two reports agree")


def test_a_timing_change_above_twenty_percent_is_performance_in_either_direction():
    before = _report(_timing("slow", 1.0), _timing("fast", 1.0), _timing("steady", 1.0))
    after = _report(_timing("slow", 1.5), _timing("fast", 0.5), _timing("steady", 1.2))
    result = triage_regression(before, after)
    assert [(item["name"], item["direction"]) for item in result.data["performance"]] == [
        ("fast", "faster"),
        ("slow", "slower"),
    ]
    assert result.data["performance"][1]["change_percent"] == 50.0
    assert result.data["errors"] == []
    assert "- slow: 1 s became 1.5 s, 50% slower" in result.text
    assert TIMING_THRESHOLD == 0.20


def test_numeric_drift_beyond_the_tolerance_is_listed_separately():
    before = _report({"name": "integral", "kind": "numeric", "actual": 1.0, "tolerance": 1e-6})
    within = _report({"name": "integral", "kind": "numeric", "actual": 1.0 + 1e-9, "tolerance": 1e-6})
    beyond = _report({"name": "integral", "kind": "numeric", "actual": 1.01, "tolerance": 1e-6})
    assert not any(triage_regression(before, within).data.values())
    result = triage_regression(before, beyond)
    assert [item["name"] for item in result.data["numeric"]] == ["integral"]
    assert "**Numeric drift**" in result.text


def test_a_benchmark_that_stopped_computing_is_an_error():
    after = _report({"name": "cells", "kind": "exact", "passed": False, "reason": "overflow"})
    result = triage_regression(_report(_exact("cells", 33)), after)
    (error,) = result.data["errors"]
    assert error["after"] is None
    assert "no longer computes: overflow" in error["reason"]


def test_added_and_removed_benchmarks_are_listed():
    result = triage_regression(_report(_exact("old", 1)), _report(_exact("new", 1)))
    assert result.data["added"] == ["new"]
    assert result.data["removed"] == ["old"]
    assert "**Added benchmarks:** new" in result.text
    assert "**Removed benchmarks:** old" in result.text


def test_a_long_value_is_shortened_in_the_finding():
    result = triage_regression(_report(_exact("big", "a" * 500)), _report(_exact("big", "b" * 500)))
    assert len(result.data["errors"][0]["before"]) == 200


def test_the_real_suite_compared_with_itself_has_no_exact_error(tmp_path):
    report = run_regression_suite(directory=tmp_path)
    result = triage_regression(report, report)
    assert not any(result.data.values())
    assert isinstance(report, Result)


def test_a_result_object_and_a_dictionary_are_both_accepted():
    wrapped = Result(_report(_exact("cells", 33)), Provenance(Status.EXACT, "test"))
    assert triage_regression(wrapped, _report(_exact("cells", 34))).data["errors"]


def test_the_model_summary_follows_the_computed_findings():
    client = mock_client(["The benchmark f_vector changed, so treat this as an error."])
    result = triage_regression(
        _report(_exact("f_vector", [1, 4, 10])),
        _report(_exact("f_vector", [1, 4, 11])),
        client=client,
    )
    assert result.text.index("**Errors**") < result.text.index("**Summary**")
    assert result.text.endswith("treat this as an error.")
    assert result.data["errors"]
    assert result.label is Label.VERIFIED
    messages = client.responder.calls[-1]["messages"]
    assert "- f_vector: the exact value changed" in next(
        m.content for m in reversed(messages) if m.role == "user"
    )
    assert TRIAGE_PROMPT.name == "triage-summary"


def test_a_summary_with_an_invented_number_is_downgraded_but_the_findings_stay():
    client = mock_client(["About 977 benchmarks failed."])
    result = triage_regression(_report(_exact("cells", 33)), _report(_exact("cells", 34)), client=client)
    assert result.label is Label.UNVERIFIED
    assert "- cells: the exact value changed (before 33, after 34)" in result.text


def test_no_model_call_is_made_when_the_reports_agree():
    client = mock_client([])
    result = triage_regression(_report(_exact("cells", 33)), _report(_exact("cells", 33)), client=client)
    assert client.responder.calls == []
    assert result.label is Label.VERIFIED


def test_the_findings_are_returned_when_the_model_is_unavailable():
    result = triage_regression(
        _report(_exact("cells", 33)), _report(_exact("cells", 34)), client=mock_client([])
    )
    assert result.data["errors"]
    assert any("model was unavailable" in warning for warning in result.warnings)


@pytest.mark.parametrize("report", [{}, {"results": "none"}, {"results": [{"kind": "exact"}]}, 42])
def test_a_malformed_report_is_refused(report):
    with pytest.raises(ValidationError):
        triage_regression(report, _report())
