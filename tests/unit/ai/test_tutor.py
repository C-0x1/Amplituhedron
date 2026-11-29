"""Teaching: explanations from the library's definitions, and a Socratic session with four fixed stages."""

from __future__ import annotations

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.tutor import LEVELS, STAGES, SocraticSession, explain_concept
from amplituhedron.core.errors import ValidationError
from amplituhedron.research.explain import explain_topic


def test_without_a_client_the_definition_is_returned_with_its_references_and_is_cited():
    explanation = explain_topic("positroid cell")
    result = explain_concept("positroid cell")
    assert result.text.startswith(explanation.definition)
    assert result.label is Label.CITED
    assert result.citations == list(explanation.references)
    assert result.feature == "AI41"


def test_with_a_client_the_level_is_in_the_prompt():
    client = mock_client(["A cell is a stratum of the positive Grassmannian."])
    explain_concept("positroid cell", level="graduate", client=client)
    messages = client.responder.calls[-1]["messages"]
    text = next(m.content for m in reversed(messages) if m.role == "user")
    assert "graduate reader" in text


def test_the_levels_are_fixed():
    assert LEVELS == ("undergraduate", "graduate", "expert")


def test_an_unknown_level_or_topic_is_refused():
    with pytest.raises(ValidationError):
        explain_concept("positroid cell", level="child")
    with pytest.raises(ValidationError):
        explain_concept("no such topic")


def test_a_socratic_session_advances_through_its_four_stages_in_order():
    session = SocraticSession("positroid cell")
    assert session.stage == "definition"
    assert session.question() == "What is positroid cell? Give a definition in your own words."
    stages = []
    turn = None
    for answer in ["a cell", "one example", "a property", "an edge"]:
        turn = session.next(answer)
        stages.append(turn.stage)
    assert stages == list(STAGES)
    assert session.done and session.stage is None and session.question() is None
    assert turn is not None and turn.done and turn.question is None
    assert session.answers == ["a cell", "one example", "a property", "an edge"]


def test_each_turn_asks_the_question_of_the_next_stage():
    session = SocraticSession("sign flips")
    turn = session.next("a count of sign changes")
    assert turn.question == "Give one concrete example of sign flips."
    assert not turn.done


def test_a_finished_session_refuses_more_answers_and_an_empty_answer_is_refused():
    session = SocraticSession("sign flips")
    with pytest.raises(ValidationError):
        session.next("   ")
    for answer in ["a", "b", "c", "d"]:
        session.next(answer)
    with pytest.raises(ValidationError):
        session.next("e")


def test_the_model_only_phrases_the_feedback():
    client = mock_client(["Good start; think about the dimension next."])
    session = SocraticSession("sign flips", client=client)
    turn = session.next("a count of sign changes")
    assert turn.feedback == "Good start; think about the dimension next."
    assert len(client.responder.calls) == 1


def test_without_a_client_the_feedback_is_fixed_and_makes_no_call():
    client = mock_client([])
    session = SocraticSession("sign flips")
    turn = session.next("a count of sign changes")
    assert turn.feedback == "Recorded your answer for the definition stage."
    assert client.responder.calls == []


def test_an_empty_topic_is_refused():
    with pytest.raises(ValidationError):
        SocraticSession("   ")
