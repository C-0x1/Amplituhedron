"""Summaries: tables come from the records, prose comes from the model, and invented numbers are
downgraded."""

from __future__ import annotations

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.summarize import SUMMARY_RECORD_PROMPT, summarize_record, summarize_sweep
from amplituhedron.core.errors import ValidationError


def _record(run_id: str = "run-1", cells: int = 33, status: str = "done") -> dict:
    return {
        "id": run_id,
        "config": {"name": "census", "task": "cell_census", "parameters": {"k": 2, "n": 4}, "notes": ""},
        "status": status,
        "duration": 0.25,
        "outputs": {"cells": cells},
        "artifacts": [],
    }


def _last_user_text(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_the_table_is_built_from_the_record_and_the_prose_is_graded():
    summary = summarize_record(_record(), client=mock_client(["The census counted 33 cells."]))
    assert summary.text.startswith("| Field | Value |")
    assert "| output.cells | 33 |" in summary.text
    assert "| parameter.k | 2 |" in summary.text
    assert summary.label is Label.VERIFIED
    assert summary.feature == "AI34"


def test_an_invented_number_in_the_prose_is_downgraded_to_unverified():
    summary = summarize_record(_record(), client=mock_client(["The census counted 999 cells."]))
    assert summary.label is Label.UNVERIFIED
    assert "| output.cells | 33 |" in summary.text


def test_the_prompt_receives_the_facts_of_the_record():
    client = mock_client(["It finished with 33 cells."])
    summarize_record(_record(), client=client)
    text = _last_user_text(client)
    assert "- output.cells: 33" in text
    assert "- id: run-1" in text
    assert SUMMARY_RECORD_PROMPT.name == "summarize-record"


def test_an_object_with_to_dict_is_accepted_as_a_record():
    class Record:
        def to_dict(self) -> dict:
            return _record()

    summary = summarize_record(Record(), client=mock_client(["The census finished."]))
    assert "| status | done |" in summary.text


def test_a_value_that_is_not_a_record_is_refused():
    with pytest.raises(ValidationError):
        summarize_record(42, client=mock_client([]))


def test_a_sweep_table_has_one_row_per_run():
    records = [_record("run-1", 33), _record("run-2", 12, "failed")]
    summary = summarize_sweep(
        records, client=mock_client(["The first run counted more cells than the second."])
    )
    rows = [line for line in summary.text.splitlines() if line.startswith("| run-")]
    assert rows == [
        "| run-1 | done | k=2, n=4 | 0.25 |",
        "| run-2 | failed | k=2, n=4 | 0.25 |",
    ]
    assert summary.label is Label.VERIFIED


def test_an_invented_number_in_a_sweep_summary_is_downgraded():
    summary = summarize_sweep([_record()], client=mock_client(["The best run had 500 cells."]))
    assert summary.label is Label.UNVERIFIED


def test_an_empty_sweep_is_refused():
    with pytest.raises(ValidationError):
        summarize_sweep([], client=mock_client([]))
