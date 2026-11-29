"""Labels for assistant output and the result object that every assistant feature returns.

Text written by a language model is never a laboratory result by itself. Each :class:`AIResult` therefore
carries a :class:`Label` that says how far its text is backed:

``verified-by-computation``
    Every number in the text was returned by a laboratory tool during the same exchange.
``cited``
    The text is backed by entries of the laboratory's catalogues (references, statements, documentation),
    not by a computation.
``unverified``
    Model output that was not checked.
``speculative``
    A suggestion, such as a possible conjecture or a critique, that is meant to be tested.

The label is shown as the first line of :meth:`AIResult.to_markdown`, so that it cannot be overlooked in a
notebook. Labels are assigned by :mod:`amplituhedron.ai.guardrails`; they can be lowered but never raised.

Examples
--------
>>> result = AIResult("Gr(2, 4) has 33 positroid cells.", Label.UNVERIFIED, feature="AI21")
>>> print(result.to_markdown().splitlines()[0])
> Status: UNVERIFIED model output - not checked by computation or against the references
>>> weaker_label(Label.VERIFIED, Label.CITED)
<Label.CITED: 'cited'>
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from amplituhedron.ai.messages import Usage
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import from_jsonable, to_jsonable

__all__ = ["AIResult", "Label", "weaker_label"]

__features__ = ("AI16",)

_SHOWN = 200


class Label(StrEnum):
    """How far a piece of assistant output is backed, from strongest to weakest."""

    VERIFIED = "verified-by-computation"
    CITED = "cited"
    UNVERIFIED = "unverified"
    SPECULATIVE = "speculative"

    @property
    def strength(self) -> int:
        """3 for ``VERIFIED`` down to 0 for ``SPECULATIVE``."""
        return _STRENGTH[self.value]

    @property
    def status_line(self) -> str:
        """The badge line shown at the top of a rendered result."""
        return _STATUS_LINES[self.value]


_STRENGTH = {"verified-by-computation": 3, "cited": 2, "unverified": 1, "speculative": 0}
_STATUS_LINES = {
    "verified-by-computation": (
        "> Status: VERIFIED by computation - every number below was returned by a laboratory tool"
    ),
    "cited": "> Status: CITED - backed by the cited catalogue entries, not checked by computation",
    "unverified": "> Status: UNVERIFIED model output - not checked by computation or against the references",
    "speculative": "> Status: SPECULATIVE model output - a suggestion to test, not a result",
}


def weaker_label(*labels: Label | str) -> Label:
    """The weakest of the given labels.

    Raises
    ------
    ValidationError
        If no label is given.
    """
    if not labels:
        raise ValidationError("weaker_label needs at least one label")
    return min((Label(label) for label in labels), key=lambda label: label.strength)


@dataclass
class AIResult:
    """Assistant output together with its label, its evidence and its bookkeeping.

    Parameters
    ----------
    text
        The answer shown to the user.
    label
        How far the text is backed.
    evidence
        Records that support the text. A tool call is ``{"name", "arguments", "result"}``; a retrieved
        passage is ``{"kind": "passage", "name", "title", ...}``.
    citations
        The keys that the text cites. The guardrails lower the label when one of them is unknown.
    usage
        Token counts of the exchange.
    model, provider
        Which model answered.
    feature
        The feature id of the assistant feature that produced the result, for example ``"AI21"``.
    warnings
        Problems found by the guardrails, such as numbers without evidence.
    data
        The validated object when structured output was requested, otherwise ``None``.
    """

    text: str
    label: Label
    evidence: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    provider: str = ""
    feature: str = ""
    warnings: list[str] = field(default_factory=list)
    data: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValidationError("the text of an assistant result must be a string")
        try:
            self.label = Label(self.label)
        except ValueError as exc:
            raise ValidationError(
                f"unknown label {self.label!r}; use one of {[x.value for x in Label]}"
            ) from exc
        self.evidence = [dict(item) for item in self.evidence]
        self.citations = [str(key) for key in self.citations]
        self.warnings = [str(warning) for warning in self.warnings]

    @property
    def verified(self) -> bool:
        """Whether the label is ``VERIFIED``."""
        return self.label is Label.VERIFIED

    def to_markdown(self) -> str:
        """Render the result with its status line first, then the text, warnings, evidence and sources."""
        parts = [self.label.status_line, "", self.text.strip()]
        if self.warnings:
            parts += ["", "**Warnings**", *[f"- {warning}" for warning in self.warnings]]
        if self.evidence:
            parts += ["", "**Evidence**", *[f"- {_evidence_line(item)}" for item in self.evidence]]
        if self.citations:
            parts += ["", "**Citations:** " + ", ".join(f"[{key}]" for key in self.citations)]
        origin = [f"feature {self.feature}" if self.feature else "", self.model, self.provider]
        footer = " | ".join(part for part in origin if part)
        if footer:
            parts += ["", f"*{footer}*"]
        return "\n".join(parts)

    def _repr_markdown_(self) -> str:
        """Rich display in notebooks."""
        return self.to_markdown()

    def to_dict(self) -> dict[str, Any]:
        """A JSON-compatible dictionary; :meth:`from_dict` reverses it."""
        return {
            "text": self.text,
            "label": self.label.value,
            "evidence": to_jsonable(self.evidence),
            "citations": list(self.citations),
            "usage": {"input_tokens": self.usage.input_tokens, "output_tokens": self.usage.output_tokens},
            "model": self.model,
            "provider": self.provider,
            "feature": self.feature,
            "warnings": list(self.warnings),
            "data": to_jsonable(self.data),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AIResult:
        """Rebuild a result from :meth:`to_dict` output."""
        missing = sorted({"text", "label"} - set(data))
        if missing:
            raise ValidationError(f"missing keys for an assistant result: {missing}")
        usage = data.get("usage") or {}
        return cls(
            text=data["text"],
            label=data["label"],
            evidence=from_jsonable(data.get("evidence") or []),
            citations=list(data.get("citations") or []),
            usage=Usage(int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))),
            model=str(data.get("model", "")),
            provider=str(data.get("provider", "")),
            feature=str(data.get("feature", "")),
            warnings=list(data.get("warnings") or []),
            data=from_jsonable(data.get("data")),
        )


def _short(value: Any) -> str:
    """Compact JSON of a value, shortened to a readable length."""
    try:
        text = json.dumps(to_jsonable(value), ensure_ascii=False)
    except ValidationError:
        text = repr(value)
    return text if len(text) <= _SHOWN else text[: _SHOWN - 3] + "..."


def _evidence_line(item: Mapping[str, Any]) -> str:
    """One line of the evidence list of :meth:`AIResult.to_markdown`."""
    name = str(item.get("name", "evidence"))
    if item.get("kind") == "passage":
        title = str(item.get("title", "")).strip()
        return f"passage [{name}]" + (f": {title}" if title else "")
    arguments = item.get("arguments")
    call = name
    if isinstance(arguments, Mapping):
        call = f"{name}({', '.join(f'{key}={_short(value)}' for key, value in arguments.items())})"
    result = item.get("result")
    if isinstance(result, Mapping) and "ok" in result:
        if not result["ok"]:
            return f"`{call}` failed: {result.get('error', 'error')}: {result.get('message', '')}".rstrip(
                ": "
            )
        status = f" (status: {result['status']})" if result.get("status") else ""
        return f"`{call}` returned `{_short(result.get('result'))}`{status}"
    return f"`{call}` returned `{_short(result)}`"
