"""Critique of an argument: possible gaps, unclear steps and checks, always labelled speculative.

A critique is a reading by a model, not a verification. Its result is always labelled ``speculative``, and
its markdown opens with :data:`CRITIQUE_NOTICE`, which says so. A critique that finds nothing does not show
that the argument is correct.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> reply = '{"gaps": ["n = 2 is not treated"], "unclear_steps": [], "suggested_checks": ["test n = 3"]}'
>>> result = critique("Every cell has 2**n - 1 members.", client=mock_client([reply]))
>>> result.label.value, result.to_markdown().startswith(CRITIQUE_NOTICE)
('speculative', True)
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError

__all__ = ["CRITIQUE_NOTICE", "CRITIQUE_PROMPT", "CRITIQUE_SCHEMA", "CritiqueResult", "critique"]
__features__ = ("AI29",)

CRITIQUE_NOTICE = (
    "**Speculative critique.** The points below are possible gaps and checks suggested by a model. "
    "This is not a verification of the proof. The absence of a listed gap does not show that the "
    "argument is correct."
)
"""The fixed notice that opens the markdown of every critique."""

CRITIQUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "gaps": {"type": "array", "items": {"type": "string"}},
        "unclear_steps": {"type": "array", "items": {"type": "string"}},
        "suggested_checks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["gaps", "unclear_steps", "suggested_checks"],
}
"""The JSON Schema of the critique: three lists of short sentences."""

CRITIQUE_PROMPT = register_prompt(
    PromptTemplate(
        "proof-critique",
        "1",
        "Read the argument below and list the possible gaps, the unclear steps and the checks a careful "
        "reader would make. Reply with JSON in the fields gaps, unclear_steps and suggested_checks. Do not "
        "say that the argument is correct or incorrect.\n\nArgument:\n{{argument}}",
    )
)
"""The prompt template of :func:`critique`."""

_FEATURE = "AI29"


class CritiqueResult(AIResult):
    """An assistant result whose markdown opens with :data:`CRITIQUE_NOTICE`, then the usual status line."""

    def to_markdown(self) -> str:
        """The critique with the fixed notice first, then the usual rendering with its status line."""
        return f"{CRITIQUE_NOTICE}\n\n{super().to_markdown()}"


def _section(title: str, items: list[str]) -> str:
    bullets = "\n".join(f"- {item}" for item in items) if items else "- none listed"
    return f"**{title}**\n\n{bullets}"


def critique(argument_text: str, client: SupportsComplete | None = None) -> AIResult:
    """Critique an argument: list possible gaps, unclear steps and checks, labelled speculative.

    Parameters
    ----------
    argument_text
        The argument to read, in plain text or Markdown.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        A :class:`CritiqueResult` labelled ``speculative``.

    Raises
    ------
    ValidationError
        If the argument is empty.
    """
    if not isinstance(argument_text, str) or not argument_text.strip():
        raise ValidationError("critique needs the argument as text")
    run = run_copilot(
        _FEATURE,
        CRITIQUE_PROMPT.name,
        {"argument": argument_text.strip()},
        client=client,
        schema=CRITIQUE_SCHEMA,
    )
    data = run.data or {}
    text = "\n\n".join(
        [
            _section("Possible gaps", list(data.get("gaps", []))),
            _section("Unclear steps", list(data.get("unclear_steps", []))),
            _section("Suggested checks", list(data.get("suggested_checks", []))),
        ]
    )
    shared = {field.name: getattr(run, field.name) for field in fields(AIResult)}
    shared.update(text=text, label=Label.SPECULATIVE, evidence=[], citations=[])
    return CritiqueResult(**shared)
