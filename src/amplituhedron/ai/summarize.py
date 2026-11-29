"""Summaries of experiments: tables are built in code, prose by the model, and every number is checked.

The table in a summary is built by the laboratory from the record itself, so every value in it is a stored
value. The
prose is written by the model from the same facts and is graded like any other answer: a number that does
not appear
in the record lowers the label to UNVERIFIED.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> record = {
...     "id": "run-1",
...     "config": {"name": "census", "task": "cell_census", "parameters": {"k": 2, "n": 4}},
...     "status": "done",
...     "duration": 0.25,
...     "outputs": {"cells": 33},
...     "artifacts": [],
... }
>>> summary = summarize_record(record, client=mock_client(["The census finished and counted 33 cells."]))
>>> summary.label.value
'verified-by-computation'
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError

__all__ = ["SUMMARY_RECORD_PROMPT", "SUMMARY_SWEEP_PROMPT", "summarize_record", "summarize_sweep"]
__features__ = ("AI34",)

_FEATURE = "AI34"

SUMMARY_RECORD_PROMPT = register_prompt(
    PromptTemplate(
        "summarize-record",
        "1",
        "Summarise the experiment below in two short paragraphs for a researcher. Use only the numbers "
        "listed in "
        "the facts; do not compute or estimate any other number.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of :func:`summarize_record`."""

SUMMARY_SWEEP_PROMPT = register_prompt(
    PromptTemplate(
        "summarize-sweep",
        "1",
        "Summarise the sweep below in two short paragraphs. Name the runs that stand out and say what the "
        "table "
        "does not show. Use only the numbers listed in the facts.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of :func:`summarize_sweep`."""


def summarize_record(record: Any, client: SupportsComplete | None = None) -> AIResult:
    """Summarise one experiment record: a table built in code and prose written by the model.

    Parameters
    ----------
    record
        An :class:`~amplituhedron.experiments.runner.ExperimentRecord`, or a mapping with the same keys.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The table followed by the prose. The label comes from grading the prose against the record.

    Raises
    ------
    ValidationError
        If the record is neither a record nor a mapping.
    """
    data = _as_mapping(record)
    rows = _record_rows(data)
    facts = "\n".join(f"- {label}: {value}" for label, value in rows)
    evidence = [
        {
            "name": "experiment_record",
            "arguments": {"id": _cell(data.get("id"))},
            "result": dict(rows),
        }
    ]
    reply = run_copilot(
        _FEATURE, SUMMARY_RECORD_PROMPT.name, {"facts": facts}, client=client, evidence=evidence
    )
    return _with_table(reply, _markdown_table(("Field", "Value"), rows))


def summarize_sweep(records: Sequence[Any], client: SupportsComplete | None = None) -> AIResult:
    """Summarise several records: one table row per run, and prose written by the model.

    Parameters
    ----------
    records
        Experiment records, or mappings with the same keys.
    client
        The chat client; ``None`` uses the configured client.

    Raises
    ------
    ValidationError
        If there are no records or one of them is not a record or a mapping.
    """
    if not records:
        raise ValidationError("summarize_sweep needs at least one record")
    items = [_as_mapping(record) for record in records]
    runs = [_run_row(item) for item in items]
    lines = [f"- runs: {len(items)}"]
    for run_id, status, params, duration in runs:
        lines.append(f"- {run_id}: status {status}, parameters {params}, duration {duration} s")
    facts = "\n".join(lines)
    evidence = [
        {
            "name": "sweep_records",
            "arguments": {"count": len(items)},
            "result": {"rows": ["|".join(row) for row in runs]},
        }
    ]
    reply = run_copilot(
        _FEATURE, SUMMARY_SWEEP_PROMPT.name, {"facts": facts}, client=client, evidence=evidence
    )
    return _with_table(reply, _markdown_table(("Run", "Status", "Parameters", "Duration (s)"), runs))


def _as_mapping(record: Any) -> dict[str, Any]:
    if hasattr(record, "to_dict") and callable(record.to_dict):
        data = record.to_dict()
    elif isinstance(record, Mapping):
        data = record
    else:
        raise ValidationError("a record must be an experiment record or a mapping")
    if not isinstance(data, Mapping):
        raise ValidationError("a record must convert to a mapping")
    return dict(data)


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _cell(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _pairs(prefix: str, value: Any) -> list[tuple[str, str]]:
    if isinstance(value, Mapping):
        pairs: list[tuple[str, str]] = []
        for key, inner in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            pairs.extend(_pairs(name, inner))
        return pairs
    return [(prefix, _cell(value))]


def _record_rows(data: Mapping[str, Any]) -> list[tuple[str, str]]:
    config = _mapping_or_empty(data.get("config"))
    rows = [
        ("id", _cell(data.get("id"))),
        ("task", _cell(config.get("task"))),
        ("status", _cell(data.get("status"))),
        ("duration (s)", _cell(data.get("duration"))),
    ]
    rows += _pairs("parameter", config.get("parameters") or {})
    rows += _pairs("output", data.get("outputs") or {})
    return rows


def _run_row(item: Mapping[str, Any]) -> tuple[str, str, str, str]:
    config = _mapping_or_empty(item.get("config"))
    params = ", ".join(f"{label}={value}" for label, value in _pairs("", config.get("parameters") or {}))
    return (
        _cell(item.get("id")),
        _cell(item.get("status")),
        params or "none",
        _cell(item.get("duration")),
    )


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    divider = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([line(headers), divider, *(line(row) for row in rows)])


def _with_table(reply: AIResult, table: str) -> AIResult:
    return replace(reply, text=f"{table}\n\n{reply.text}")
