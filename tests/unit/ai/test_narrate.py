"""Narrations of provenance and of computation steps: the status word, the facts and the grading."""

from __future__ import annotations

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.narrate import narrate_provenance, narrate_steps
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status


def _prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def _result() -> Result:
    provenance = Provenance(
        Status.EXACT,
        "bounded affine permutations enumerated and compared in the Le order",
        assumptions=("full rank matrices",),
        references=("Postnikov2006",),
    )
    return Result(33, provenance)


def test_provenance_prompt_carries_status_method_assumptions_and_references():
    client = mock_client(["The count is exact, from the Le order [Postnikov2006]."])
    narrate_provenance(_result(), client=client)
    prompt = _prompt(client)
    assert "status: exact" in prompt
    assert "method: bounded affine permutations enumerated" in prompt
    assert "assumptions: full rank matrices" in prompt
    assert "references: Postnikov2006" in prompt


def test_the_status_word_is_appended_when_the_reply_omits_it():
    client = mock_client(["The count was found by enumeration."])
    result = narrate_provenance(_result(), client=client)
    assert result.text.endswith("Status: exact.")
    assert any("status word was appended" in warning for warning in result.warnings)


def test_a_status_word_inside_a_longer_word_does_not_count():
    client = mock_client(["The count was obtained exactly."])
    result = narrate_provenance(_result(), client=client)
    assert result.text.endswith("Status: exact.")


def test_a_reply_that_states_the_status_is_kept_unchanged():
    client = mock_client(["The count is exact [Postnikov2006]."])
    result = narrate_provenance(_result(), client=client)
    assert result.text == "The count is exact [Postnikov2006]."
    assert result.warnings == []
    assert result.label is Label.VERIFIED  # the provenance record is the laboratory computation


def test_narrate_provenance_refuses_a_bare_value():
    with pytest.raises(ValidationError):
        narrate_provenance(33, client=mock_client(["unused"]))  # type: ignore[arg-type]


STEPS = [
    {"description": "count the cells of Gr(2, 4)", "result": 33},
    {"description": "check the Plucker relations", "result": 0},
]


def test_steps_prompt_lists_each_step_with_its_result():
    client = mock_client(["The count is 33, and the relations hold."])
    result = narrate_steps(STEPS, client=client)
    prompt = _prompt(client)
    assert "step 1: count the cells of Gr(2, 4); result 33" in prompt
    assert "step 2: check the Plucker relations; result 0" in prompt
    assert result.label is Label.VERIFIED
    assert [item["name"] for item in result.evidence] == ["step", "step"]


def test_steps_reply_with_a_new_number_is_unverified():
    client = mock_client(["The count is 34."])
    assert narrate_steps(STEPS, client=client).label is Label.UNVERIFIED


def test_steps_without_a_result_are_listed_without_one():
    client = mock_client(["The first step is a description only."])
    narrate_steps([{"description": "read the matrix"}], client=client)
    assert "step 1: read the matrix" in _prompt(client)


@pytest.mark.parametrize("bad", [[], [{"result": 3}], [{"description": "  "}]])
def test_steps_must_have_descriptions(bad):
    with pytest.raises(ValidationError):
        narrate_steps(bad, client=mock_client(["unused"]))
