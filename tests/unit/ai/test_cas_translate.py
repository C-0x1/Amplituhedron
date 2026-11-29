"""CAS translation: objects and plain expressions are exact, and free text is never called verified."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy

from amplituhedron.ai import cas_translate
from amplituhedron.ai.cas_translate import CAS_TRANSLATE_PROMPT, translate
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError
from amplituhedron.interop.cas import to_macaulay2, to_mathematica, to_sage
from amplituhedron.positroids.affine import AffinePermutation

MATRIX = [[Fraction(1, 2), 0, 1], [0, 1, Fraction(3, 4)]]
PROSE = "the determinant of the two by two matrix with rows a, b and c, d"


def test_a_matrix_goes_through_the_exact_writer_for_mathematica():
    client = mock_client([])
    result = translate(MATRIX, "mathematica", client=client)
    assert result.text == to_mathematica(MATRIX)
    assert result.label is Label.VERIFIED
    assert result.data == {"route": "exact", "target": "mathematica"}
    assert result.evidence[0]["name"] == "to_mathematica"
    assert result.feature == "AI52"
    assert client.responder.calls == []


@pytest.mark.parametrize(("target", "writer"), [("macaulay2", to_macaulay2), ("sage", to_sage)])
def test_the_other_systems_use_their_exact_writers(target, writer):
    assert translate(MATRIX, target).text == writer(MATRIX)
    cell = AffinePermutation((3, 4, 5, 6))
    assert translate(cell, target).text == writer(cell)


def test_mathematica_is_the_default_target():
    x = sympy.Symbol("x")
    assert translate(x**2 + 1).text == to_mathematica(x**2 + 1)


def test_a_plain_expression_as_text_is_exact_and_makes_no_model_call():
    client = mock_client([])
    result = translate("(x + 1)**2 / 3", "mathematica", client=client)
    x = sympy.Symbol("x")
    assert result.text == to_mathematica((x + 1) ** 2 / 3)
    assert result.label is Label.VERIFIED
    assert result.data["route"] == "exact"
    assert client.responder.calls == []


def test_free_text_that_survives_the_round_trip_is_checked_but_stays_unverified():
    client = mock_client(["```mathematica\na*d - b*c\n```"])
    result = translate(PROSE, "mathematica", client=client)
    assert result.text == "a*d - b*c"
    assert result.label is Label.UNVERIFIED
    assert result.data["route"] == "model"
    assert result.data["syntax_checked"] is True
    assert result.data["reads_back_as"] == "a*d - b*c"
    assert any("was not checked" in warning for warning in result.warnings)
    messages = client.responder.calls[-1]["messages"]
    assert PROSE in next(m.content for m in reversed(messages) if m.role == "user")
    assert CAS_TRANSLATE_PROMPT.name == "cas-translate"


def test_free_text_whose_code_does_not_parse_is_unverified_with_the_reason():
    result = translate(PROSE, "mathematica", client=mock_client(["this is not ) code"]))
    assert result.label is Label.UNVERIFIED
    assert result.data["syntax_checked"] is False
    assert result.data["reads_back_as"] is None
    assert any("did not survive the Mathematica round trip" in warning for warning in result.warnings)


def test_code_that_reads_back_differently_does_not_survive(monkeypatch):
    monkeypatch.setattr(cas_translate, "mathematica_roundtrip", lambda parsed: parsed + 1)
    result = translate(PROSE, "mathematica", client=mock_client(["a*d - b*c"]))
    assert result.data["syntax_checked"] is False
    assert any("reads back as" in warning for warning in result.warnings)


def test_code_that_cannot_be_written_back_does_not_survive(monkeypatch):
    def broken(parsed):
        raise RuntimeError("no printer")

    monkeypatch.setattr(cas_translate, "mathematica_roundtrip", broken)
    result = translate(PROSE, "mathematica", client=mock_client(["a*d - b*c"]))
    assert result.data["syntax_checked"] is False
    assert any("cannot be written back (RuntimeError)" in warning for warning in result.warnings)


@pytest.mark.parametrize("target", ["macaulay2", "sage"])
def test_free_text_for_a_system_without_a_parser_is_unverified_and_says_so(target):
    result = translate(PROSE, target, client=mock_client(["det(matrix)"]))
    assert result.text == "det(matrix)"
    assert result.label is Label.UNVERIFIED
    assert result.data["syntax_checked"] is False
    assert any(f"no parser for {target}" in warning for warning in result.warnings)


def test_bad_arguments_are_refused():
    with pytest.raises(ValidationError):
        translate(MATRIX, "maple")
    with pytest.raises(ValidationError):
        translate("   ", "mathematica")
    with pytest.raises(ValidationError):
        translate(object(), "mathematica")
