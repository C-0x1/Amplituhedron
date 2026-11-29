"""API help: search without a model, and answers whose function names are checked against the package."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.api_helper import HOW_DO_I_PROMPT, find_function, how_do_i
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError


def test_find_function_ranks_public_names_without_a_model():
    hits = find_function("count positroid cells", top_k=3)
    assert hits[0][0] == "amplituhedron.positroids.enumeration.count_cells"
    assert all(isinstance(score, float) for _, score in hits)


def test_an_empty_query_is_refused():
    with pytest.raises(ValidationError):
        find_function("  ")


def test_without_a_client_the_closest_public_names_are_listed_and_cited():
    result = how_do_i("count positroid cells")
    assert "`amplituhedron.positroids.enumeration.count_cells`" in result.text
    assert result.label is Label.CITED
    assert result.feature == "AI44"


def test_a_name_that_does_not_exist_is_stripped_from_the_answer_and_the_list_with_a_warning():
    reply = json.dumps(
        {
            "answer": "Call `count_cells` for the count, or `count_everything` for a guess.",
            "functions": ["count_cells", "count_everything"],
        }
    )
    result = how_do_i("count positroid cells", client=mock_client([reply]))
    assert result.data["functions"] == ["count_cells"]
    assert "count_everything" not in result.text
    assert "(a name that is not in the library)" in result.text
    assert any("count_everything" in warning for warning in result.warnings)


def test_the_candidates_are_offered_to_the_model_in_the_prompt():
    reply = json.dumps({"answer": "Use `count_cells`.", "functions": ["count_cells"]})
    client = mock_client([reply])
    how_do_i("count positroid cells", client=client)
    messages = client.responder.calls[-1]["messages"]
    text = next(m.content for m in reversed(messages) if m.role == "user")
    assert "- amplituhedron.positroids.enumeration.count_cells:" in text
    assert HOW_DO_I_PROMPT.name == "how-do-i"


def test_a_question_that_matches_no_public_name_makes_no_model_call():
    client = mock_client([])
    result = how_do_i("zzqqxxyy", client=client)
    assert result.label is Label.UNVERIFIED
    assert client.responder.calls == []


def test_an_empty_question_is_refused():
    with pytest.raises(ValidationError):
        how_do_i("")
