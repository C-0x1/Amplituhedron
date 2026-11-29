"""The ask-the-laboratory copilot: tool use, grading of the final answer and the rendered question."""

from __future__ import annotations

import pytest

from amplituhedron.ai.ask import ASK_PROMPT, ask_laboratory
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client, tool_call_reply
from amplituhedron.core.errors import ValidationError

QUESTION = "How many positroid cells does Gr(2, 4) have?"


def _last_user_text(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_the_question_is_rendered_into_the_prompt():
    client = mock_client(["It depends on the cell."])
    ask_laboratory(QUESTION, client=client)
    assert QUESTION in _last_user_text(client)
    assert ASK_PROMPT.name == "ask-laboratory"


def test_a_tool_computed_count_repeated_in_the_answer_is_verified():
    client = mock_client(
        [tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2, 4) has 33 positroid cells."]
    )
    result = ask_laboratory(QUESTION, client=client)
    assert result.feature == "AI21"
    assert result.label is Label.VERIFIED
    assert result.evidence[0]["name"] == "count_cells"
    assert result.evidence[0]["arguments"] == {"k": 2, "n": 4}
    assert result.evidence[0]["result"]["result"] == 33


def test_a_number_that_no_tool_computed_keeps_the_answer_unverified():
    client = mock_client(
        [tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2, 4) has 34 positroid cells."]
    )
    result = ask_laboratory(QUESTION, client=client)
    assert result.label is Label.UNVERIFIED
    assert any("34" in warning for warning in result.warnings)


def test_every_registered_tool_is_offered_to_the_model():
    client = mock_client(["Gr(2, 4) has 33 positroid cells."])
    ask_laboratory(QUESTION, client=client)
    offered = {spec.name for spec in client.responder.calls[-1]["tools"]}
    assert {"count_cells", "classify_positivity", "amplituhedron_point"} <= offered
    assert len(offered) >= 20


def test_an_answer_without_tools_is_not_verified():
    client = mock_client(["That needs a definition of the cell first."])
    result = ask_laboratory("What is a cell?", client=client)
    assert result.label is not Label.VERIFIED
    assert result.evidence == []


def test_an_empty_question_is_refused():
    with pytest.raises(ValidationError):
        ask_laboratory("   ", client=mock_client(["unused"]))
