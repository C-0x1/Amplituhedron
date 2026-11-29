"""Regression triage: a deterministic comparison of two benchmark reports, with an optional summary.

:func:`triage_regression` compares two reports of the regression suite, benchmark by benchmark.
A changed exact value is an error. A numeric value that moved by more than its tolerance is a
numeric drift. A timing that changed by more than 20% in either direction is a performance
finding. Benchmarks present in only one report are listed as added or removed. The comparison
is done in code and is the same on every run. A model, when a client is given, only writes a
short summary of the findings, and that summary is graded like any other answer.

Examples
--------
>>> before = {"results": [{"name": "cells", "kind": "exact", "actual": 33}]}
>>> after = {"results": [{"name": "cells", "kind": "exact", "actual": 34}]}
>>> triage_regression(before, after).data["errors"]
[{'name': 'cells', 'before': '33', 'after': '34', 'reason': 'the exact value changed'}]
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import dumps
from amplituhedron.core.status import Result

__all__ = ["TIMING_THRESHOLD", "TRIAGE_PROMPT", "triage_regression"]
__features__ = ("AI51",)

TIMING_THRESHOLD = 0.20
"""A timing that changes by more than this fraction of the earlier timing is a performance finding."""

_FEATURE = "AI51"
_SHOWN = 200

TRIAGE_PROMPT = register_prompt(
    PromptTemplate(
        "triage-summary",
        "1",
        "Summarise the regression findings below in two or three sentences for the person who must act "
        "on them. Name the errors first. Use only the names and numbers in the findings.\n\n"
        "Findings:\n{{findings}}",
    )
)
"""The prompt template of the optional summary."""


def triage_regression(
    before: Mapping[str, Any] | Result[Any],
    after: Mapping[str, Any] | Result[Any],
    client: SupportsComplete | None = None,
) -> AIResult:
    """Compare two reports of the regression suite and sort the differences by kind.

    Parameters
    ----------
    before, after
        Two reports of :func:`~amplituhedron.experiments.benchmarks.run_regression_suite`:
        either the results themselves or their ``value`` dictionaries. Each needs a list
        ``results`` whose entries have a ``name``, a ``kind`` and, when computed, an ``actual``.
    client
        The chat client, used only for a summary. ``None`` makes no model call. No call is made
        either when the reports do not differ.

    Returns
    -------
    AIResult
        The findings as text. ``data`` holds the lists ``errors`` (changed exact values and
        benchmarks that stopped computing), ``numeric`` (drift beyond the tolerance),
        ``performance`` (timings that changed by more than :data:`TIMING_THRESHOLD`), ``added``
        and ``removed``. The label is VERIFIED for the comparison alone, and the label of the
        summary when a model wrote one.

    Raises
    ------
    ValidationError
        If a report has no list of results, or an entry has no name.
    """
    old, new = _entries(before, "before"), _entries(after, "after")
    data: dict[str, Any] = {
        "errors": [],
        "numeric": [],
        "performance": [],
        "added": sorted(set(new) - set(old)),
        "removed": sorted(set(old) - set(new)),
    }
    for name in sorted(set(old) & set(new)):
        _compare(name, old[name], new[name], data)
    lines = _lines(data)
    evidence = [{"name": "compare_benchmark_reports", "arguments": {}, "result": data}]
    result = AIResult(
        text="\n".join(lines),
        label=Label.VERIFIED,
        evidence=evidence,
        feature=_FEATURE,
        data=data,
    )
    if client is None or not any(data.values()):
        return result
    try:
        summary = run_copilot(
            _FEATURE,
            TRIAGE_PROMPT.name,
            {"findings": "\n".join(lines)},
            client=client,
            evidence=evidence,
        )
    except ProviderError as exc:
        return replace(result, warnings=[f"no summary was written because the model was unavailable: {exc}"])
    return replace(
        summary,
        text=f"{result.text}\n\n**Summary**\n{summary.text.strip()}",
        data=data,
    )


def _entries(report: Any, label: str) -> dict[str, Mapping[str, Any]]:
    value = report.value if isinstance(report, Result) else report
    results = value.get("results") if isinstance(value, Mapping) else None
    if not isinstance(results, list):
        raise ValidationError(f"the {label} report needs a list of results")
    entries: dict[str, Mapping[str, Any]] = {}
    for entry in results:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
            raise ValidationError(f"every result of the {label} report needs a name")
        entries[entry["name"]] = entry
    return entries


def _shown(value: Any) -> str:
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= _SHOWN else text[: _SHOWN - 3] + "..."


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _compare(name: str, old: Mapping[str, Any], new: Mapping[str, Any], data: dict[str, Any]) -> None:
    if "actual" not in new:
        if "actual" in old:
            reason = f"the benchmark no longer computes: {new.get('reason') or 'no reason given'}"
            data["errors"].append(
                {"name": name, "before": _shown(old["actual"]), "after": None, "reason": reason}
            )
        return
    if "actual" not in old:
        return
    kind = new.get("kind") or old.get("kind") or "exact"
    before, after = old["actual"], new["actual"]
    if kind == "timing":
        first, second = _number(before), _number(after)
        if first is None or second is None or first <= 0:
            return
        change = (second - first) / first
        if abs(change) > TIMING_THRESHOLD:
            data["performance"].append(
                {
                    "name": name,
                    "before": first,
                    "after": second,
                    "change_percent": round(100 * change, 1),
                    "direction": "slower" if change > 0 else "faster",
                }
            )
        return
    if kind == "numeric":
        first, second = _number(before), _number(after)
        tolerance = _number(new.get("tolerance")) or 0.0
        if first is not None and second is not None:
            if abs(second - first) > tolerance * max(1.0, abs(first)):
                data["numeric"].append(
                    {"name": name, "before": first, "after": second, "tolerance": tolerance}
                )
            return
    if dumps(before, indent=None) != dumps(after, indent=None):
        data["errors"].append(
            {
                "name": name,
                "before": _shown(before),
                "after": _shown(after),
                "reason": "the exact value changed",
            }
        )


def _lines(data: Mapping[str, Any]) -> list[str]:
    if not any(data.values()):
        return ["The two reports agree: no value changed and no timing moved by more than 20%."]
    lines: list[str] = []
    if data["errors"]:
        lines.append("**Errors**")
        for item in data["errors"]:
            lines.append(
                f"- {item['name']}: {item['reason']} (before {item['before']}, after {item['after']})"
            )
    if data["numeric"]:
        lines.append("**Numeric drift**")
        for item in data["numeric"]:
            lines.append(
                f"- {item['name']}: {item['before']:g} became {item['after']:g}, "
                f"beyond the tolerance {item['tolerance']:g}"
            )
    if data["performance"]:
        lines.append("**Performance**")
        for item in data["performance"]:
            lines.append(
                f"- {item['name']}: {item['before']:g} s became {item['after']:g} s, "
                f"{abs(item['change_percent']):g}% {item['direction']}"
            )
    if data["added"]:
        lines.append("**Added benchmarks:** " + ", ".join(data["added"]))
    if data["removed"]:
        lines.append("**Removed benchmarks:** " + ", ".join(data["removed"]))
    return lines
