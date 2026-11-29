"""Conjecture proposals: formulas are checked on every row, refuted with the failing row, and never proved."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.conjecture_assistant import propose_conjectures
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.enumeration import count_cells


def _cell_table(upto: int = 5) -> list[dict[str, int]]:
    return [{"k": 1, "n": n, "count": count_cells(1, n)} for n in range(1, upto + 1)]


def _reply(*formulas: str) -> str:
    proposals = [{"statement": f"conjecture {i}", "predicted_formula": f} for i, f in enumerate(formulas, 1)]
    return json.dumps({"proposals": proposals})


def _user_prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_the_table_really_counts_two_to_the_n_minus_one_cells():
    assert [row["count"] for row in _cell_table()] == [1, 3, 7, 15, 31]


def test_a_formula_that_holds_on_every_row_is_kept_open():
    client = mock_client([_reply("count = 2**n - 1")])
    (conjecture,) = propose_conjectures(_cell_table(), client=client)
    assert conjecture.status == "open"
    assert conjecture.statement == "conjecture 1"
    assert conjecture.evidence[0]["outcome"] == "consistent"
    assert conjecture.parameters == {"k": (1, 1), "n": (1, 5)}


def test_a_formula_that_fails_a_row_is_refuted_with_that_row():
    client = mock_client([_reply("count = 2**n")])
    (conjecture,) = propose_conjectures(_cell_table(), client=client)
    assert conjecture.status == "refuted"
    assert conjecture.evidence[0]["outcome"] == "counterexample"
    assert conjecture.evidence[0]["counterexample"] == {"k": 1, "n": 1, "count": 1}


def test_nothing_is_ever_marked_proved():
    client = mock_client([_reply("count = 2**n - 1", "count = 2**n", "count = n")])
    statuses = {c.status for c in propose_conjectures(_cell_table(), client=client, count=3)}
    assert statuses <= {"open", "refuted"}


@pytest.mark.parametrize(
    "formula",
    [
        "count == 2**n - 1",
        "count = m",
        "count = __import__('os').system('true')",
        "count = n +",
        "2**n = count",
        "count = 2**100",
        "count = n[0]",
    ],
)
def test_formulas_that_cannot_be_read_safely_are_dropped(formula):
    client = mock_client([_reply(formula, "count = 2**n - 1")])
    conjectures = propose_conjectures(_cell_table(), client=client, count=3)
    assert [c.statement for c in conjectures] == ["conjecture 2"]


def test_the_count_limits_the_number_of_conjectures():
    client = mock_client([_reply("count = 2**n - 1", "count = 2**n - 1", "count = 2**n")])
    assert len(propose_conjectures(_cell_table(), client=client, count=2)) == 2


def test_exact_division_is_read_without_rounding():
    client = mock_client([_reply("count = 2**n * 3 / 3 - 1")])
    (conjecture,) = propose_conjectures(_cell_table(), client=client)
    assert conjecture.status == "open"


def test_the_prompt_lists_the_columns_and_the_rows():
    client = mock_client([_reply("count = 2**n - 1")])
    propose_conjectures(_cell_table(3), client=client)
    prompt = _user_prompt(client)
    assert "Columns: k, n, count" in prompt
    assert "k=1 n=1 count=1" in prompt
    assert "k=1 n=3 count=7" in prompt


@pytest.mark.parametrize(
    ("table", "count"),
    [
        ([], 1),
        ([{"n": 1, "count": 1}, {"n": 2}], 1),
        ([{"n": 1.5, "count": 1}], 1),
        ([{"n": True, "count": 1}], 1),
        ([{"n": 1, "count": 1}], 0),
    ],
)
def test_bad_tables_and_counts_are_refused(table, count):
    with pytest.raises(ValidationError):
        propose_conjectures(table, client=mock_client(["unused"]), count=count)
