"""Captions and alternative text: deterministic without a model, and checked when a model writes them."""

from __future__ import annotations

import pytest

from amplituhedron.ai.captions import ALT_TEXT_LIMIT, alt_text_for, caption_for
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError

PROJECTION = {"kind": "projection", "subject": "the positive Grassmannian Gr(2, 4)", "points": 12}


def test_the_deterministic_alternative_text_is_stable_short_and_has_no_forbidden_opener():
    first = alt_text_for(PROJECTION).text
    second = alt_text_for(PROJECTION).text
    assert first == second == "Projection of the positive Grassmannian Gr(2, 4), drawn from 12 points."
    assert len(first) <= ALT_TEXT_LIMIT
    assert not first.lower().startswith("image of")
    assert alt_text_for(PROJECTION).label is Label.UNVERIFIED


def test_a_long_subject_is_cut_to_the_limit_with_an_ellipsis():
    text = alt_text_for({"kind": "plot", "subject": "a very long subject " * 40}).text
    assert len(text) == ALT_TEXT_LIMIT
    assert text.endswith("...")


def test_the_caption_of_a_projection_mentions_the_projection_without_a_model():
    result = caption_for(PROJECTION)
    assert "projection" in result.text.lower()
    assert result.feature == "AI39"
    assert result.label is Label.UNVERIFIED


def test_a_model_caption_without_the_word_projection_is_replaced_and_warned():
    result = caption_for(PROJECTION, client=mock_client(["The figure shows twelve points in a plane."]))
    assert "projection" in result.text.lower()
    assert result.label is Label.UNVERIFIED
    assert any("projection" in warning for warning in result.warnings)


def test_a_model_caption_that_mentions_the_projection_is_kept():
    text = "A projection of the positive Grassmannian Gr(2, 4), drawn from 12 points."
    result = caption_for(PROJECTION, client=mock_client([text]))
    assert result.text == text
    assert result.feature == "AI39"


def test_a_model_alternative_text_that_opens_with_image_of_is_replaced():
    result = alt_text_for(PROJECTION, client=mock_client(["Image of a projection with twelve points."]))
    assert result.text == "Projection of the positive Grassmannian Gr(2, 4), drawn from 12 points."
    assert result.label is Label.UNVERIFIED
    assert any("forbidden" in warning for warning in result.warnings)


def test_a_model_alternative_text_that_is_too_long_is_replaced():
    result = alt_text_for(PROJECTION, client=mock_client(["x" * (ALT_TEXT_LIMIT + 10)]))
    assert len(result.text) <= ALT_TEXT_LIMIT
    assert any("longer" in warning for warning in result.warnings)


def test_a_model_alternative_text_within_the_limit_is_kept():
    text = "A planar projection of twelve points of Gr(2, 4)."
    result = alt_text_for(PROJECTION, client=mock_client([text]))
    assert result.text == text
    assert result.feature == "AI40"


@pytest.mark.parametrize(
    "meta",
    [
        "a string",
        {"kind": "plot"},
        {"subject": "a subject"},
        {"kind": "plot", "subject": "s", "points": -1},
        {"kind": "plot", "subject": "s", "points": True},
    ],
)
def test_invalid_metadata_is_refused(meta):
    with pytest.raises(ValidationError):
        caption_for(meta)
    with pytest.raises(ValidationError):
        alt_text_for(meta)
