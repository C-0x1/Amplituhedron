"""Literature help: grounded answers, related work by retrieval and reading lists of existing keys only."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.grounded import NO_ANSWER
from amplituhedron.ai.labels import Label
from amplituhedron.ai.literature import literature_answer, reading_list, related_work
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.research.references import Reference, get_reference


def _user_prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_related_work_ranks_postnikov_first_for_plabic_graphs():
    refs = related_work("plabic graphs")
    assert refs[0].key == "Postnikov2006"
    assert all(isinstance(ref, Reference) for ref in refs)


def test_related_work_is_limited_to_top_k():
    assert len(related_work("positroids", top_k=2)) <= 2
    with pytest.raises(ValidationError):
        related_work("positroids", top_k=0)


def test_related_work_accepts_an_object_and_uses_its_class_name():
    refs = related_work(PlabicGraph)
    assert refs, "the words 'Plabic Graph' should match the plabic references"
    assert get_reference(refs[0].key) == refs[0]


def test_related_work_is_empty_when_nothing_matches():
    assert related_work("zzqqxxyy") == []


def test_related_work_refuses_an_empty_topic():
    with pytest.raises(ValidationError):
        related_work("   ")


def test_a_grounded_answer_cites_the_retrieved_key():
    client = mock_client(["Plabic graphs are described in [Postnikov2006]."])
    result = literature_answer("plabic graphs", client=client)
    assert result.feature == "AI30"
    assert result.citations == ["Postnikov2006"]
    assert result.label is Label.CITED


def test_a_citation_that_was_not_retrieved_is_removed_with_a_warning():
    client = mock_client(["Plabic graphs appear in [Fake2020] and [Postnikov2006]."])
    result = literature_answer("plabic graphs", client=client)
    assert "Fake2020" not in result.text
    assert "Postnikov2006" in result.text
    assert "unknown citation removed: Fake2020" in result.warnings


def test_a_question_with_no_matching_passage_gets_the_fixed_sentence_without_a_model_call():
    client = mock_client(["must not be used"])
    result = literature_answer("zzqqxxyy", client=client)
    assert result.text == NO_ANSWER
    assert client.responder.calls == []


def test_an_empty_literature_question_is_refused():
    with pytest.raises(ValidationError):
        literature_answer("  ", client=mock_client(["unused"]))


def test_a_reading_list_keeps_only_keys_of_the_reference_database():
    reply = json.dumps(
        {
            "items": [
                {"key": "Postnikov2006", "reason": "defines the positroid cells and their order"},
                {"key": "NotAKey2099", "reason": "an invented reference"},
            ]
        }
    )
    client = mock_client([reply])
    result = reading_list("plabic graphs", client=client)
    assert result.feature == "AI31"
    assert [item["key"] for item in result.data["items"]] == ["Postnikov2006"]
    assert "unknown key dropped: NotAKey2099" in result.warnings
    assert "[Postnikov2006]" in result.text
    assert "NotAKey2099" not in result.text
    assert result.label is Label.CITED


def test_a_reading_list_lists_the_candidates_to_the_model():
    client = mock_client([json.dumps({"items": []})])
    reading_list("plabic graphs", client=client)
    assert "- Postnikov2006:" in _user_prompt(client)


def test_duplicate_keys_in_a_reading_list_appear_once():
    reply = json.dumps(
        {
            "items": [
                {"key": "Postnikov2006", "reason": "the cells"},
                {"key": "Postnikov2006", "reason": "again"},
            ]
        }
    )
    result = reading_list("plabic graphs", client=mock_client([reply]))
    assert [item["key"] for item in result.data["items"]] == ["Postnikov2006"]


def test_a_topic_with_no_reference_gives_an_unverified_empty_list_without_a_model_call():
    client = mock_client(["must not be used"])
    result = reading_list("zzqqxxyy", client=client)
    assert result.label is Label.UNVERIFIED
    assert "no reference matches the topic" in result.warnings
    assert client.responder.calls == []
