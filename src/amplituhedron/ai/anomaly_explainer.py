"""Anomaly explanations: rules find the anomalies, and the model may pick fixes only from a fixed list.

The rules compare the numbers of a report with fixed thresholds: a condition number above 1e12 (or not
finite), a
worst maximal minor below the tolerance, a numerical rank below the expected rank, and the ill-conditioned
flag. The
findings are listed whether or not the model is available. The model is asked only which of the four fixed
recommendations fit, and any other suggestion is discarded. When the rules find nothing, the model is not
called.

Examples
--------
>>> report = {"numerical_rank": 2, "expected_rank": 2, "worst_minor": 0.5, "condition": 3.0}
>>> explain_anomaly(report).data["findings"]
[]
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.messages import ProviderError, Usage
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError

__all__ = [
    "ANOMALY_PROMPT",
    "ANOMALY_SCHEMA",
    "CONDITION_LIMIT",
    "MINOR_TOLERANCE",
    "RECOMMENDATIONS",
    "explain_anomaly",
]
__features__ = ("AI35",)

_FEATURE = "AI35"

CONDITION_LIMIT = 1e12
"""A condition number above this value is reported as an anomaly."""

MINOR_TOLERANCE = 1e-12
"""A worst maximal minor whose absolute value is below this value is reported as an anomaly."""

RECOMMENDATIONS: tuple[str, ...] = (
    "use exact mode",
    "increase precision",
    "use a different chart",
    "rescale the columns",
)
"""The only fixes that the model may recommend."""

ANOMALY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "recommendations": {
            "type": "array",
            "items": {"type": "string", "enum": list(RECOMMENDATIONS)},
        }
    },
    "required": ["recommendations"],
}
"""The JSON Schema of the model's reply: a list of fixes taken from :data:`RECOMMENDATIONS`."""

ANOMALY_PROMPT = register_prompt(
    PromptTemplate(
        "anomaly-recommendations",
        "1",
        "A numerical check found the problems listed below. Recommend the fixes that fit, choosing only from "
        "this "
        "list: {{options}}. Reply with JSON that has one key, recommendations, holding a list of those "
        "fixes. Do not "
        "propose any other fix.\n\nFindings:\n{{findings}}",
    )
)
"""The prompt template of :func:`explain_anomaly`."""


def explain_anomaly(report: Mapping[str, Any], client: SupportsComplete | None = None) -> AIResult:
    """Explain the anomalies of a numerical report.

    Parameters
    ----------
    report
        A report such as the ``value`` of :func:`~amplituhedron.numerical.degeneracy.degeneracy_report`.
    client
        The chat client; ``None`` uses the configured client. It is not called when the rules find nothing.

    Returns
    -------
    AIResult
        The rule findings, and the recommendations the model chose from the fixed list. ``data`` holds
        ``findings`` and ``recommendations``. If the model is unavailable, the findings are still returned and
        a warning says that no recommendation was made.

    Raises
    ------
    ValidationError
        If the report is not a mapping.
    """
    if not isinstance(report, Mapping):
        raise ValidationError("explain_anomaly needs a report, a mapping of numbers")
    findings = _findings(report)
    evidence = [{"name": "numerical_report", "arguments": {}, "result": dict(report)}]
    if not findings:
        return AIResult(
            text="The rules found no anomaly in this report. That is not a proof that the matrix is well "
            "conditioned.",
            label=Label.VERIFIED,
            evidence=evidence,
            feature=_FEATURE,
            data={"findings": [], "recommendations": []},
        )
    notes: list[str] = []
    recommendations: list[str] = []
    usage, model, provider = Usage(), "", ""
    try:
        reply = run_copilot(
            _FEATURE,
            ANOMALY_PROMPT.name,
            {"options": "; ".join(RECOMMENDATIONS), "findings": "\n".join(f"- {item}" for item in findings)},
            client=client,
            evidence=evidence,
            schema=ANOMALY_SCHEMA,
        )
    except ProviderError as exc:
        notes.append(f"no recommendation was made because the model was unavailable: {exc}")
    else:
        chosen = (reply.data or {}).get("recommendations", [])
        allowed = [item for item in chosen if item in RECOMMENDATIONS]
        if len(allowed) != len(chosen):
            notes.append("a suggested fix outside the fixed list was discarded")
        recommendations = list(dict.fromkeys(allowed))
        usage, model, provider = reply.usage, reply.model, reply.provider
    lines = ["**Findings from the rules**"] + [f"- {item}" for item in findings]
    if recommendations:
        lines += ["", "**Recommended from the fixed list**"] + [f"- {item}" for item in recommendations]
    return AIResult(
        text="\n".join(lines),
        label=Label.VERIFIED,
        evidence=evidence,
        usage=usage,
        model=model,
        provider=provider,
        feature=_FEATURE,
        warnings=notes,
        data={"findings": findings, "recommendations": recommendations},
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _findings(report: Mapping[str, Any]) -> list[str]:
    found: list[str] = []
    condition = _number(report.get("condition"))
    if condition is not None and (not math.isfinite(condition) or condition > CONDITION_LIMIT):
        found.append(f"the condition number is {condition:.3e}, above the limit {CONDITION_LIMIT:.0e}")
    worst = _number(report.get("worst_minor"))
    if worst is not None and (not math.isfinite(worst) or abs(worst) < MINOR_TOLERANCE):
        found.append(f"the worst maximal minor is {worst:.3e}, below the tolerance {MINOR_TOLERANCE:.0e}")
    rank = _number(report.get("numerical_rank"))
    expected = _number(report.get("expected_rank"))
    if rank is not None and expected is not None and rank < expected:
        found.append(f"the numerical rank {rank:g} is below the expected rank {expected:g}")
    if report.get("ill_conditioned") is True:
        found.append("the report marks the matrix as ill-conditioned")
    return found
