"""Prose for provenance and procedures: how a result was obtained, and the steps that produced it.

:func:`narrate_provenance` turns the method, assumptions, references and status of a
:class:`~amplituhedron.core.status.Result` into a paragraph. The status word is always present in the
text: when the model leaves it out, it is appended and a warning says so. :func:`narrate_steps` narrates
a list of computation steps, each with the value it produced.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> from amplituhedron.core.status import Provenance, Result, Status
>>> result = Result(33, Provenance(Status.EXACT, "enumeration of bounded affine permutations"))
>>> narrate_provenance(result, client=mock_client(["The count was obtained by exact arithmetic."])).text
'The count was obtained by exact arithmetic.'
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Result, Status

__all__ = ["NARRATE_PROMPT", "narrate_provenance", "narrate_steps"]
__features__ = ("AI24",)

NARRATE_PROMPT = register_prompt(
    PromptTemplate(
        "narrate-facts",
        "1",
        "Write a short, plain paragraph about the subject below. Use only the facts listed here. State the "
        "status word exactly as given, cite the references by their keys in square brackets, and do not add "
        "numbers or claims that are not in the list.\n\nSubject: {{subject}}\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of the narrations of this module."""


def _record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments, "result": result}


def _lines(facts: Sequence[tuple[str, str]]) -> str:
    return "\n".join(f"- {label}: {value}" for label, value in facts)


def narrate_provenance(result: Result, client: SupportsComplete | None = None) -> AIResult:
    """Narrate how a result was obtained: its method, assumptions, references and status.

    Parameters
    ----------
    result
        A result of the laboratory with its provenance.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The narration. Its text always contains the status word, verbatim.

    Raises
    ------
    ValidationError
        If the argument is not a :class:`~amplituhedron.core.status.Result`.
    """
    if not isinstance(result, Result):
        raise ValidationError("narrate_provenance needs a Result with its provenance")
    provenance = result.provenance
    status = Status(provenance.status).value
    facts = [
        ("status", status),
        ("method", provenance.method),
        ("assumptions", "; ".join(provenance.assumptions) or "none"),
        ("references", ", ".join(provenance.references) or "none"),
    ]
    evidence = [
        _record(
            "provenance",
            {"value_type": type(result.value).__name__},
            {
                "status": status,
                "method": provenance.method,
                "assumptions": list(provenance.assumptions),
                "references": list(provenance.references),
            },
        )
    ]
    narration = run_copilot(
        "AI24",
        NARRATE_PROMPT.name,
        {"subject": "how a computed result was obtained", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )
    if not re.search(rf"\b{re.escape(status)}\b", narration.text):
        narration = replace(
            narration,
            text=f"{narration.text.rstrip()}\n\nStatus: {status}.",
            warnings=[*narration.warnings, "the status word was appended because the reply omitted it"],
        )
    return narration


def narrate_steps(steps: Sequence[Mapping[str, Any]], client: SupportsComplete | None = None) -> AIResult:
    """Narrate a list of computation steps, each with its description and the value it produced.

    Parameters
    ----------
    steps
        Records ``{"description": str, "result": value}``. The result is optional.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The narration, labelled by the step results it repeats.

    Raises
    ------
    ValidationError
        If there are no steps or a step has no description.
    """
    items = [dict(step) for step in steps]
    if not items:
        raise ValidationError("narrate_steps needs at least one step")
    facts: list[tuple[str, str]] = []
    evidence: list[dict[str, Any]] = []
    for index, step in enumerate(items, 1):
        description = step.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValidationError(f"step {index} needs a description")
        result = step.get("result")
        text = description.strip() if result is None else f"{description.strip()}; result {result}"
        facts.append((f"step {index}", text))
        evidence.append(_record("step", {"index": index, "description": description.strip()}, result))
    return run_copilot(
        "AI24",
        NARRATE_PROMPT.name,
        {"subject": "a sequence of computation steps", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )
