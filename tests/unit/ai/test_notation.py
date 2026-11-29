"""Notation conversions: exact results in the evidence, round trips over every cell, graded explanations."""

from __future__ import annotations

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.notation import (
    NOTATIONS,
    _from_affine,
    _to_affine,
    convention_table,
    translate_notation,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.le_network import le_of_affine
from amplituhedron.positroids.necklace import necklace_from_affine

CELL = (2, 5, 4, 7)


def _prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_each_notation_of_the_example_cell_is_the_laboratory_conversion():
    f = AffinePermutation(CELL)
    assert _from_affine(f, "affine") == [2, 5, 4, 7]
    assert _from_affine(f, "one-based") == [2, 1, 4, 3]
    assert _from_affine(f, "zero-based") == [1, 0, 3, 2]
    assert _from_affine(f, "decorated") == {"permutation": [2, 1, 4, 3], "coloops": []}
    assert _from_affine(f, "necklace") == [list(B) for B in necklace_from_affine(f)]
    diagram = le_of_affine(f)
    assert _from_affine(f, "le") == {"fill": [list(row) for row in diagram.fill], "n": diagram.n}


def test_translate_puts_the_exact_converted_object_into_the_evidence():
    client = mock_client(["The shifted permutation is the window of the cell."])
    result = translate_notation([2, 1, 4, 3], "one-based", "affine", client=client)
    assert result.feature == "AI25"
    assert result.evidence[-1]["name"] == "translate_notation"
    assert result.evidence[-1]["result"] == [2, 5, 4, 7]


def test_the_prompt_carries_the_converted_object_and_its_window():
    client = mock_client(["The window is [2, 5, 4, 7]."])
    result = translate_notation([2, 1, 4, 3], "one-based", "affine", client=client)
    prompt = _prompt(client)
    assert "converted object: [2, 5, 4, 7]" in prompt
    assert "source notation: one-based" in prompt
    assert result.label is Label.VERIFIED


def test_a_reply_with_a_number_outside_the_computation_is_unverified():
    client = mock_client(["The window is [2, 5, 4, 9]."])
    result = translate_notation([2, 1, 4, 3], "one-based", "affine", client=client)
    assert result.label is Label.UNVERIFIED


@pytest.mark.parametrize("source", NOTATIONS)
@pytest.mark.parametrize("target", NOTATIONS)
def test_every_pair_of_notations_converts_the_cell_exactly(source, target):
    f = AffinePermutation((2, 5, 4, 7))
    obj = _from_affine(f, source)
    client = mock_client([f"The cell is written as {_from_affine(f, target)}."])
    result = translate_notation(obj, source, target, client=client)
    assert result.evidence[-1]["result"] == _from_affine(f, target)


def test_decorated_notation_round_trips_every_cell_of_the_grassmannian():
    for f in enumerate_cells(2, 4):
        assert _to_affine(_from_affine(f, "decorated"), "decorated") == f


def test_one_based_notation_round_trips_the_cells_without_coloops():
    for f in enumerate_cells(2, 4):
        if not f.coloops():
            assert _to_affine(_from_affine(f, "one-based"), "one-based") == f


def test_a_coloop_outside_the_fixed_points_is_refused():
    with pytest.raises(ValidationError):
        _to_affine({"permutation": [2, 1, 4, 3], "coloops": [1]}, "decorated")


def test_a_non_permutation_is_refused():
    with pytest.raises(ValidationError):
        _to_affine([1, 1, 2, 3], "one-based")


def test_an_unknown_notation_is_refused():
    with pytest.raises(ValidationError):
        translate_notation([2, 1, 4, 3], "one-based", "polar", client=mock_client(["unused"]))


def test_coloops_are_reported_when_the_target_cannot_show_them():
    result = translate_notation([3, 2], "affine", "one-based", client=mock_client(["unused"]))
    assert result.evidence[-1]["result"] == [1, 2]
    assert any("coloops [1]" in warning for warning in result.warnings)


def test_convention_table_lists_every_notation_with_a_computed_example():
    table = convention_table()
    assert [row["notation"] for row in table] == list(NOTATIONS)
    assert table[0]["example"] == "[2, 5, 4, 7]"
    assert all(set(row) == {"notation", "meaning", "example"} for row in table)
