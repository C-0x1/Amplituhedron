"""Grounded answers: citation extraction, removal of unknown citations and the no-answer path."""

from __future__ import annotations

import pytest

from amplituhedron.ai.grounded import (
    GROUNDED_PROMPT,
    NO_ANSWER,
    answer_with_citations,
    extract_citations,
    strip_unknown_citations,
)
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.messages import ChatResponse, Usage
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.prompts import LAB_ASSISTANT, get_prompt
from amplituhedron.ai.retrieval import BM25Index, Document, reference_documents
from amplituhedron.core.errors import ValidationError

QUESTION = "Who introduced plabic graphs and networks?"


@pytest.fixture(scope="module")
def references():
    return BM25Index(reference_documents())


def test_extract_citations_reads_keys_in_order_without_repeats():
    text = "See [Postnikov2006], then [Oh2011; KnutsonLamSpeyer2013] and again [Postnikov2006]."
    assert extract_citations(text) == ["Postnikov2006", "Oh2011", "KnutsonLamSpeyer2013"]


def test_empty_parts_of_a_bracket_are_ignored():
    assert extract_citations("see [Postnikov2006,, Oh2011;]") == ["Postnikov2006", "Oh2011"]


def test_extract_citations_accepts_locators_and_catalogue_identifiers():
    text = "By [Postnikov2006, Theorem 6.5] and [def.positroid-cell], see [Oh2011 Section 2] and [AI19]."
    assert extract_citations(text) == ["Postnikov2006", "def.positroid-cell", "Oh2011", "AI19"]


@pytest.mark.parametrize(
    "text",
    [
        "the set [n] and the interval [0, 1]",
        "indices [n-1], [k+1], [i, j] and [x1, x2]",
        "a [link2docs](https://example.org) in Markdown",
        "[Section 3] and [see above]",
        "no brackets at all",
        "",
    ],
)
def test_mathematical_brackets_and_links_are_not_citations(text):
    assert extract_citations(text) == []
    assert strip_unknown_citations(text, {"Postnikov2006"}) == (text, [], [])


def test_known_keys_are_recognised_whatever_they_look_like():
    assert extract_citations("see [notes] and [n]", known={"notes"}) == ["notes"]
    assert strip_unknown_citations("see [notes] and [n]", {"notes"}) == ("see [notes] and [n]", ["notes"], [])


def test_strip_unknown_citations_removes_only_the_unknown_keys():
    text = "Positroids [Postnikov2006] are cells [Fake2020]. Networks too [Postnikov2006, Fake2020, p. 7]."
    clean, kept, removed = strip_unknown_citations(text, {"Postnikov2006"})
    assert clean == "Positroids [Postnikov2006] are cells. Networks too [Postnikov2006, p. 7]."
    assert kept == ["Postnikov2006"]
    assert removed == ["Fake2020"]


def test_a_bracket_that_loses_all_its_keys_disappears_with_its_locator():
    clean, kept, removed = strip_unknown_citations("True [Fake2020, Theorem 2]; also [Other1999].", set())
    assert clean == "True; also."
    assert kept == []
    assert removed == ["Fake2020", "Other1999"]


def test_answer_keeps_the_retrieved_citation_and_strips_the_invented_one(references):
    reply = "Plabic graphs and networks were introduced by Postnikov [Postnikov2006] [Fake2020]."
    client = mock_client([ChatResponse(reply, usage=Usage(300, 20))])
    result = answer_with_citations(client, QUESTION, index=references)
    assert isinstance(result, AIResult)
    assert result.text == "Plabic graphs and networks were introduced by Postnikov [Postnikov2006]."
    assert "[Postnikov2006]" in result.text and "[Fake2020]" not in result.text
    assert result.citations == ["Postnikov2006"]
    assert result.warnings == ["unknown citation removed: Fake2020"]
    assert result.label is Label.CITED
    assert result.feature == "AI20"
    assert result.usage == Usage(300, 20)
    assert result.model == "mock-1" and result.provider == "mock"
    assert len(client.responder.calls) == 1


def test_the_prompt_lists_the_passages_with_their_keys(references):
    client = mock_client(["Postnikov [Postnikov2006]."])
    result = answer_with_citations(client, QUESTION, index=references, top_k=3)
    request = client.responder.calls[0]
    assert request["tools"] == []
    system_message, user_message = request["messages"]
    assert system_message.role == "system"
    assert system_message.content == get_prompt(LAB_ASSISTANT).render()
    assert (
        "[Postnikov2006] (reference) Total positivity, Grassmannians, and networks:" in user_message.content
    )
    assert f"Question: {QUESTION}" in user_message.content
    assert NO_ANSWER in user_message.content
    assert user_message.content.count("(reference)") == len(result.evidence) <= 3
    assert result.evidence[0] == {
        "kind": "passage",
        "name": "Postnikov2006",
        "title": "Total positivity, Grassmannians, and networks",
        "document_kind": "reference",
        "score": result.evidence[0]["score"],
    }
    assert result.evidence[0]["score"] > 0


def test_a_zero_score_query_returns_the_fixed_sentence_without_calling_the_model(references):
    client = mock_client(["this reply must never be requested"])
    result = answer_with_citations(client, "zzzzqqqq xylophone", index=references)
    assert result.text == NO_ANSWER == "The reference database does not contain an answer to this question."
    assert result.label is Label.UNVERIFIED
    assert result.citations == [] and result.evidence == []
    assert result.feature == "AI20"
    assert client.responder.calls == []


def test_an_answer_without_citations_is_unverified(references):
    client = mock_client(["Plabic graphs were introduced by Postnikov."])
    result = answer_with_citations(client, QUESTION, index=references)
    assert result.label is Label.UNVERIFIED
    assert result.citations == []
    assert result.warnings == ["the answer cites none of the retrieved passages"]


def test_an_answer_whose_only_citation_is_invented_is_unverified(references):
    client = mock_client(["It is classical [Fake2020]."])
    result = answer_with_citations(client, QUESTION, index=references)
    assert result.text == "It is classical."
    assert result.label is Label.UNVERIFIED
    assert result.warnings == [
        "unknown citation removed: Fake2020",
        "the answer cites none of the retrieved passages",
    ]


def test_the_model_may_decline_with_the_fixed_sentence(references):
    result = answer_with_citations(mock_client([NO_ANSWER]), QUESTION, index=references)
    assert result.text == NO_ANSWER
    assert result.label is Label.UNVERIFIED
    assert result.warnings == []


def test_numbers_in_a_cited_answer_are_flagged_as_not_computed(references):
    client = mock_client(["Gr(2, 4) has 33 positroid cells [Postnikov2006]."])
    result = answer_with_citations(client, QUESTION, index=references)
    assert result.label is Label.CITED
    assert result.warnings == ["numbers without supporting computation: 2, 4, 33"]


def test_a_real_key_that_was_not_retrieved_is_removed_too():
    index = BM25Index([Document("note-1", "Plabic networks", "Plabic graphs and networks.", "docs")])
    client = mock_client(["They are due to Postnikov [Postnikov2006], as the note says [note-1]."])
    result = answer_with_citations(client, QUESTION, index=index)
    assert result.text == "They are due to Postnikov, as the note says [note-1]."
    assert result.citations == ["note-1"]
    assert result.label is Label.CITED
    assert result.warnings == ["unknown citation removed: Postnikov2006"]


def test_long_passages_are_shortened_in_the_prompt():
    index = BM25Index([Document("long", "long", "plabic " + "word " * 500, "docs")])
    client = mock_client(["Yes [long]."])
    answer_with_citations(client, QUESTION, index=index)
    prompt = client.responder.calls[0]["messages"][1].content
    line = next(line for line in prompt.splitlines() if line.startswith("[long]"))
    assert line.endswith("...")
    assert len(line) < 760
    assert line.startswith("[long] (docs) plabic word")


def test_the_default_index_is_used_when_none_is_given():
    client = mock_client(["Use count_cells [amplituhedron.positroids.enumeration.count_cells]."])
    result = answer_with_citations(client, "Which function counts positroid cells?")
    assert result.citations == ["amplituhedron.positroids.enumeration.count_cells"]
    assert result.label is Label.CITED


def test_the_question_must_be_text(references):
    for bad in ("", "   ", None, 7):
        with pytest.raises(ValidationError, match="non-empty string"):
            answer_with_citations(mock_client(["x"]), bad, index=references)


def test_the_prompt_template_is_registered():
    assert get_prompt("grounded-answer") is GROUNDED_PROMPT
    assert GROUNDED_PROMPT.variables == ("example_key", "no_answer", "passages", "question")
