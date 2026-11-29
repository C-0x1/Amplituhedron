"""LaTeX writing: balance checks, one repair round, labels and the lint rules."""

from __future__ import annotations

import pytest

from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.latex_writer import KINDS, lint_latex, write_latex
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError


def _user_prompts(client) -> list[str]:
    return [
        next(m.content for m in reversed(call["messages"]) if m.role == "user")
        for call in client.responder.calls
    ]


def test_a_balanced_first_reply_is_returned_without_a_repair():
    client = mock_client([r"\frac{1}{2}"])
    result = write_latex("one half", kind="equation", client=client)
    assert result.feature == "AI26"
    assert result.text == r"\frac{1}{2}"
    assert len(client.responder.calls) == 1
    assert "of kind equation" in _user_prompts(client)[0]


def test_an_unbalanced_first_reply_is_repaired_once():
    client = mock_client([r"\frac{1}{2", r"\frac{1}{2}"])
    result = write_latex("one half", kind="equation", client=client)
    assert result.text == r"\frac{1}{2}"
    assert len(client.responder.calls) == 2
    assert "has unbalanced braces" in _user_prompts(client)[1]
    assert r"\frac{1}{2" in _user_prompts(client)[1]
    assert any("repair round balanced" in warning for warning in result.warnings)


def test_output_that_stays_unbalanced_is_labelled_unverified_with_a_warning():
    client = mock_client([r"\begin{align} x", r"\begin{align} x &= 1"])
    result = write_latex("a system", kind="table", client=client)
    assert result.label is Label.UNVERIFIED
    assert any("still unbalanced" in warning for warning in result.warnings)
    assert len(client.responder.calls) == 2


def test_the_kind_is_part_of_the_prompt():
    client = mock_client([r"\begin{tabular}{cc} a & b \end{tabular}"])
    write_latex("two columns", kind="table", client=client)
    assert "of kind table" in _user_prompts(client)[0]


def test_an_assistant_result_supplies_its_text_and_its_evidence():
    source = AIResult(
        text="The cell has dimension 2.",
        label=Label.VERIFIED,
        evidence=[{"name": "dimension", "arguments": {}, "result": 2}],
    )
    client = mock_client([r"$\dim = 2$"])
    result = write_latex(source, kind="equation", client=client)
    assert "The cell has dimension 2." in _user_prompts(client)[0]
    assert result.evidence == source.evidence


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError):
        write_latex("x", kind="figure", client=mock_client(["unused"]))


def test_empty_content_is_refused():
    with pytest.raises(ValidationError):
        write_latex("   ", client=mock_client(["unused"]))


def test_a_non_text_argument_is_refused():
    with pytest.raises(ValidationError):
        write_latex(42, client=mock_client(["unused"]))  # type: ignore[arg-type]


def test_known_kinds_are_the_three_documented_ones():
    assert KINDS == ("equation", "paragraph", "table")


def test_lint_reports_unbalanced_braces():
    assert lint_latex(r"\frac{1}{2") == ["braces or environments do not pair up"]


def test_lint_reports_an_unclosed_inline_dollar_but_not_an_escaped_one():
    assert lint_latex("price $x") == ["an inline dollar sign is not closed"]
    assert lint_latex(r"price \$x") == []


def test_lint_reports_mismatched_left_and_right():
    assert lint_latex(r"\left( x") == ["\\left appears 1 times and \\right 0 times"]
    assert lint_latex(r"\leftarrow x") == []


def test_lint_reports_unicode_scripts():
    assert lint_latex("x₂") == ["Unicode subscripts or superscripts; write _ or ^ instead"]


def test_lint_is_empty_for_clean_latex():
    assert lint_latex(r"$x^{2} + \left( y \right)$") == []


def test_lint_warnings_are_added_to_a_balanced_result():
    client = mock_client(["price $x_2"])
    result = write_latex("a price", kind="paragraph", client=client)
    assert "an inline dollar sign is not closed" in result.warnings
