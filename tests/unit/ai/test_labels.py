"""Labels and assistant results: ordering, rendering with a status line, and serialisation."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from amplituhedron.ai.labels import AIResult, Label, weaker_label
from amplituhedron.ai.messages import Usage
from amplituhedron.core.errors import ValidationError

TOOL_EVENT = {
    "name": "count_cells",
    "arguments": {"k": 2, "n": 4},
    "result": {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"},
}
FAILED_EVENT = {
    "name": "count_cells",
    "arguments": {"k": 9, "n": 4},
    "result": {"ok": False, "error": "ValidationError", "message": "need 0 <= k <= n", "tool": "count_cells"},
}
PASSAGE = {
    "kind": "passage",
    "name": "Postnikov2006",
    "title": "Total positivity, Grassmannians, and networks",
}


def full_result() -> AIResult:
    return AIResult(
        text="Gr(2, 4) has 33 positroid cells [Postnikov2006].",
        label=Label.VERIFIED,
        evidence=[TOOL_EVENT, PASSAGE],
        citations=["Postnikov2006"],
        usage=Usage(120, 14),
        model="mock-1",
        provider="mock",
        feature="AI21",
        warnings=[],
    )


def test_label_values_are_the_documented_strings():
    assert [label.value for label in Label] == [
        "verified-by-computation",
        "cited",
        "unverified",
        "speculative",
    ]


def test_labels_are_ordered_by_strength():
    ordered = sorted(Label, key=lambda label: label.strength, reverse=True)
    assert ordered == [Label.VERIFIED, Label.CITED, Label.UNVERIFIED, Label.SPECULATIVE]
    assert weaker_label(Label.VERIFIED, Label.UNVERIFIED) is Label.UNVERIFIED
    assert weaker_label("cited", Label.SPECULATIVE, Label.VERIFIED) is Label.SPECULATIVE
    assert weaker_label(Label.CITED) is Label.CITED
    with pytest.raises(ValidationError):
        weaker_label()


@pytest.mark.parametrize(
    ("label", "fragment"),
    [
        (Label.VERIFIED, "> Status: VERIFIED by computation"),
        (Label.CITED, "> Status: CITED"),
        (Label.UNVERIFIED, "> Status: UNVERIFIED model output"),
        (Label.SPECULATIVE, "> Status: SPECULATIVE model output"),
    ],
)
def test_to_markdown_starts_with_the_status_line(label, fragment):
    markdown = AIResult("Some answer.", label).to_markdown()
    assert markdown.splitlines()[0].startswith(fragment)
    assert markdown.splitlines()[0] == label.status_line
    assert "Some answer." in markdown


def test_to_markdown_lists_evidence_citations_and_origin():
    markdown = full_result().to_markdown()
    assert "- `count_cells(k=2, n=4)` returned `33` (status: exact)" in markdown
    assert "- passage [Postnikov2006]: Total positivity, Grassmannians, and networks" in markdown
    assert "**Citations:** [Postnikov2006]" in markdown
    assert markdown.splitlines()[-1] == "*feature AI21 | mock-1 | mock*"
    assert "**Warnings**" not in markdown


def test_to_markdown_shows_warnings_and_failed_tool_calls():
    result = AIResult("x", Label.UNVERIFIED, evidence=[FAILED_EVENT], warnings=["unsupported number: 5"])
    markdown = result.to_markdown()
    assert "**Warnings**\n- unsupported number: 5" in markdown
    assert "- `count_cells(k=9, n=4)` failed: ValidationError: need 0 <= k <= n" in markdown


def test_evidence_without_the_tool_shape_and_long_values_are_rendered_compactly():
    local = {"name": "local-computation", "result": Fraction(13, 18000)}
    long = {"name": "big", "arguments": {"rows": list(range(200))}, "result": {"ok": True, "result": "y"}}
    markdown = AIResult("x", Label.UNVERIFIED, evidence=[local, long, {"result": object()}]).to_markdown()
    assert '`local-computation` returned `{"$frac": "13/18000"}`' in markdown
    assert "..." in markdown
    assert "`evidence` returned `<object object at" in markdown


def test_a_bare_result_has_only_the_status_line_and_the_text():
    assert AIResult(" Hello. ", "unverified").to_markdown() == f"{Label.UNVERIFIED.status_line}\n\nHello."


def test_notebook_display_uses_the_markdown():
    result = full_result()
    assert result._repr_markdown_() == result.to_markdown()


def test_to_dict_is_json_compatible_and_round_trips():
    result = full_result()
    data = result.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["label"] == "verified-by-computation"
    assert data["usage"] == {"input_tokens": 120, "output_tokens": 14}
    assert data["feature"] == "AI21"
    assert AIResult.from_dict(data) == result


def test_round_trip_keeps_exact_values_and_structured_data():
    result = AIResult(
        '{"value": "13/18000"}',
        Label.CITED,
        evidence=[{"name": "local", "result": Fraction(13, 18000)}],
        data={"value": "13/18000", "window": [2, 5, 4, 7]},
    )
    again = AIResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert again.evidence[0]["result"] == Fraction(13, 18000)
    assert again.data == {"value": "13/18000", "window": [2, 5, 4, 7]}
    assert again == result


def test_strings_are_accepted_as_labels_and_lists_are_copied():
    evidence = [TOOL_EVENT]
    result = AIResult("x", "cited", evidence=evidence, citations=("Postnikov2006",))
    assert result.label is Label.CITED
    assert not result.verified
    assert full_result().verified
    result.evidence.append(PASSAGE)
    assert len(evidence) == 1
    assert result.citations == ["Postnikov2006"]


def test_invalid_results_are_rejected():
    with pytest.raises(ValidationError, match="unknown label"):
        AIResult("x", "certain")
    with pytest.raises(ValidationError, match="must be a string"):
        AIResult(None, Label.CITED)
    with pytest.raises(ValidationError, match="missing keys"):
        AIResult.from_dict({"text": "x"})
