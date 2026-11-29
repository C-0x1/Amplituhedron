"""Proof critiques: always speculative, always opened by the notice, and never a verification."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.proof_critic import CRITIQUE_NOTICE, CritiqueResult, critique
from amplituhedron.core.errors import ValidationError

ARGUMENT = "Every positroid cell of Gr(1, n) has 2**n - 1 members, by induction on n."
REPLY = json.dumps(
    {
        "gaps": ["the base case n = 1 is not stated"],
        "unclear_steps": ["the step from n to n + 1 uses an unstated bound"],
        "suggested_checks": ["count the cells of Gr(1, 4) by computation"],
    }
)


def _user_prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_a_critique_is_speculative_and_opens_with_the_notice():
    result = critique(ARGUMENT, client=mock_client([REPLY]))
    assert isinstance(result, CritiqueResult)
    assert isinstance(result, AIResult)
    assert result.label is Label.SPECULATIVE
    assert result.to_markdown().startswith(CRITIQUE_NOTICE)
    assert "not a verification of the proof" in CRITIQUE_NOTICE


def test_the_markdown_keeps_the_status_line_after_the_notice():
    markdown = critique(ARGUMENT, client=mock_client([REPLY])).to_markdown()
    assert Label.SPECULATIVE.status_line in markdown
    assert markdown.index(CRITIQUE_NOTICE) < markdown.index(Label.SPECULATIVE.status_line)


def test_the_three_sections_list_the_items_of_the_reply():
    result = critique(ARGUMENT, client=mock_client([REPLY]))
    assert "**Possible gaps**" in result.text
    assert "- the base case n = 1 is not stated" in result.text
    assert "- the step from n to n + 1 uses an unstated bound" in result.text
    assert "- count the cells of Gr(1, 4) by computation" in result.text


def test_a_reply_that_claims_the_argument_is_correct_does_not_raise_the_label():
    claim = json.dumps({"gaps": [], "unclear_steps": [], "suggested_checks": ["This proves the theorem."]})
    result = critique(ARGUMENT, client=mock_client([claim]))
    assert result.label is Label.SPECULATIVE


def test_an_empty_list_of_gaps_is_shown_as_none_listed():
    empty = json.dumps({"gaps": [], "unclear_steps": [], "suggested_checks": []})
    result = critique(ARGUMENT, client=mock_client([empty]))
    assert result.text.count("- none listed") == 3


def test_the_argument_is_part_of_the_prompt():
    client = mock_client([REPLY])
    critique(ARGUMENT, client=client)
    assert ARGUMENT in _user_prompt(client)
    assert "Do not say that the argument is correct" in _user_prompt(client)


def test_an_empty_argument_is_refused():
    with pytest.raises(ValidationError):
        critique("  ", client=mock_client(["unused"]))
