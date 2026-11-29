"""The anomaly explainer: rules find the anomalies, and the model may recommend only from the fixed list."""

from __future__ import annotations

import json
import math

from amplituhedron.ai.anomaly_explainer import RECOMMENDATIONS, explain_anomaly
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client

CLEAN = {
    "shape": [2, 4],
    "numerical_rank": 2,
    "expected_rank": 2,
    "near_zero_minors": 0,
    "worst_minor": 0.5,
    "condition": 3.0,
    "ill_conditioned": False,
    "recommendation": "ok",
}


def test_the_fixed_list_has_the_four_recommendations():
    assert set(RECOMMENDATIONS) == {
        "use exact mode",
        "increase precision",
        "use a different chart",
        "rescale the columns",
    }


def test_a_clean_report_has_no_findings_and_no_model_call():
    client = mock_client([])
    result = explain_anomaly(CLEAN, client=client)
    assert result.data == {"findings": [], "recommendations": []}
    assert result.label is Label.VERIFIED
    assert "no anomaly" in result.text
    assert client.responder.calls == []


def test_a_huge_condition_number_is_a_finding_and_the_model_picks_fixes():
    report = {**CLEAN, "condition": 1e13, "ill_conditioned": True}
    client = mock_client([json.dumps({"recommendations": ["use exact mode", "increase precision"]})])
    result = explain_anomaly(report, client=client)
    assert any("condition number" in item for item in result.data["findings"])
    assert any("ill-conditioned" in item for item in result.data["findings"])
    assert result.data["recommendations"] == ["use exact mode", "increase precision"]
    assert len(client.responder.calls) == 1
    assert "Recommended from the fixed list" in result.text


def test_a_minor_below_the_tolerance_is_a_finding():
    result = explain_anomaly({**CLEAN, "worst_minor": 0.0}, client=mock_client([]))
    assert any("below the tolerance" in item for item in result.data["findings"])


def test_a_rank_deficit_is_a_finding():
    result = explain_anomaly({**CLEAN, "numerical_rank": 1}, client=mock_client([]))
    assert any("below the expected rank 2" in item for item in result.data["findings"])


def test_a_condition_number_that_is_not_finite_is_a_finding():
    result = explain_anomaly({**CLEAN, "condition": math.inf}, client=mock_client([]))
    assert any("condition number" in item for item in result.data["findings"])


def test_findings_are_listed_even_when_the_model_is_unavailable():
    result = explain_anomaly({**CLEAN, "condition": 1e13}, client=mock_client([]))
    assert result.data["findings"]
    assert result.data["recommendations"] == []
    assert any("model was unavailable" in note for note in result.warnings)


def test_a_suggestion_outside_the_fixed_list_never_reaches_the_result():
    replies = [
        json.dumps({"recommendations": ["buy a bigger computer"]}),
        json.dumps({"recommendations": ["rescale the columns"]}),
    ]
    result = explain_anomaly({**CLEAN, "condition": 1e13}, client=mock_client(replies))
    assert result.data["recommendations"] == ["rescale the columns"]
    assert "buy a bigger computer" not in result.text
