"""Figure captions and alternative text, written from the figure metadata.

Every figure carries metadata written by the code that drew it: its kind, its subject and, when
known, its number of points. caption_for writes one or two sentences from that metadata.
alt_text_for writes a description for screen readers of at most 250 characters, which does not open
with the words image of. Without a model client both are built deterministically, so their output
then never depends on a model.

Examples
--------
>>> alt_text_for({"kind": "projection", "subject": "the positive Grassmannian Gr(2, 4)", "points": 12}).text
'Projection of the positive Grassmannian Gr(2, 4), drawn from 12 points.'
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError

__all__ = ["ALT_TEXT_LIMIT", "ALT_TEXT_PROMPT", "CAPTION_PROMPT", "alt_text_for", "caption_for"]
__features__ = ("AI39", "AI40")

ALT_TEXT_LIMIT = 250
"""The longest alternative text, in characters."""

_FORBIDDEN_OPENERS = ("image of", "an image", "picture of", "a picture", "photo of")
_CAPTION_FEATURE = "AI39"
_ALT_FEATURE = "AI40"

CAPTION_PROMPT = register_prompt(
    PromptTemplate(
        "figure-caption",
        "1",
        "Write a caption of one or two sentences for the figure described below. Say that it is a projection "
        "when the facts say so. Use only the numbers in the facts.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of :func:`caption_for`."""

ALT_TEXT_PROMPT = register_prompt(
    PromptTemplate(
        "figure-alt-text",
        "1",
        "Write alternative text for the figure described below: at most 250 characters, and do not start "
        "with the words image of. Use only the numbers in the facts.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of :func:`alt_text_for`."""


def caption_for(figure_meta: Mapping[str, Any], client: SupportsComplete | None = None) -> AIResult:
    """A caption of one or two sentences for a figure.

    Parameters
    ----------
    figure_meta
        ``kind`` (for example ``"projection"`` or ``"plot"``), ``subject`` and, optionally, ``points``.
    client
        The chat client. ``None`` gives the deterministic caption and makes no model call.

    Returns
    -------
    AIResult
        When the kind is ``"projection"``, the caption contains the word projection. If the model omits it,
        the deterministic caption is used, labelled UNVERIFIED, with a warning.

    Raises
    ------
    ValidationError
        If the metadata lacks a kind or a subject, or the number of points is not a non-negative integer.
    """
    meta = _metadata(figure_meta)
    fallback = _caption(meta)
    if client is None:
        return AIResult(text=fallback, label=Label.UNVERIFIED, feature=_CAPTION_FEATURE)
    reply = run_copilot(
        _CAPTION_FEATURE,
        CAPTION_PROMPT.name,
        {"facts": _facts(meta)},
        client=client,
        evidence=[_evidence(meta)],
    )
    text = reply.text.strip()
    if meta["kind"] == "projection" and "projection" not in text.lower():
        warning = "the model did not mention the projection; the deterministic caption is used"
        return replace(
            reply,
            text=fallback,
            label=Label.UNVERIFIED,
            warnings=[*reply.warnings, warning],
        )
    return replace(reply, text=text)


def alt_text_for(figure_meta: Mapping[str, Any], client: SupportsComplete | None = None) -> AIResult:
    """Alternative text for a figure, at most 250 characters and without the opener image of.

    Parameters
    ----------
    figure_meta
        The same metadata as :func:`caption_for`.
    client
        The chat client. ``None`` gives the deterministic text and makes no model call.

    Returns
    -------
    AIResult
        The alternative text. A model text that is too long, or that opens with a forbidden phrase, is
        replaced by the deterministic text, labelled UNVERIFIED, with a warning.

    Raises
    ------
    ValidationError
        If the metadata is not valid (see :func:`caption_for`).
    """
    meta = _metadata(figure_meta)
    fallback = _alt(meta)
    if client is None:
        return AIResult(text=fallback, label=Label.UNVERIFIED, feature=_ALT_FEATURE)
    reply = run_copilot(
        _ALT_FEATURE,
        ALT_TEXT_PROMPT.name,
        {"facts": _facts(meta)},
        client=client,
        evidence=[_evidence(meta)],
    )
    text = " ".join(reply.text.split())
    problems = []
    if not text:
        problems.append("it is empty")
    if len(text) > ALT_TEXT_LIMIT:
        problems.append(f"it is longer than {ALT_TEXT_LIMIT} characters")
    if text.lower().startswith(_FORBIDDEN_OPENERS):
        problems.append("it opens with a forbidden phrase")
    if problems:
        warning = "the model's alternative text was replaced: " + "; ".join(problems)
        return replace(reply, text=fallback, label=Label.UNVERIFIED, warnings=[*reply.warnings, warning])
    return replace(reply, text=text)


def _metadata(figure_meta: Any) -> dict[str, Any]:
    if not isinstance(figure_meta, Mapping):
        raise ValidationError("the figure metadata must be a mapping")
    kind = figure_meta.get("kind")
    subject = figure_meta.get("subject")
    if not isinstance(kind, str) or not kind.strip():
        raise ValidationError("the figure metadata needs a kind, for example projection or plot")
    if not isinstance(subject, str) or not subject.strip():
        raise ValidationError("the figure metadata needs a subject")
    points = figure_meta.get("points")
    if points is not None and (isinstance(points, bool) or not isinstance(points, int) or points < 0):
        raise ValidationError("points must be a non-negative integer when it is given")
    meta: dict[str, Any] = {"kind": kind.strip().lower(), "subject": subject.strip()}
    if points is not None:
        meta["points"] = points
    return meta


def _caption(meta: Mapping[str, Any]) -> str:
    text = f"A {meta['kind']} of {meta['subject']}"
    if "points" in meta:
        text += f", drawn from {meta['points']} points"
    return text + "."


def _alt(meta: Mapping[str, Any]) -> str:
    text = f"{meta['kind'].capitalize()} of {meta['subject']}"
    if "points" in meta:
        text += f", drawn from {meta['points']} points"
    text += "."
    if len(text) > ALT_TEXT_LIMIT:
        text = text[: ALT_TEXT_LIMIT - 3].rstrip() + "..."
    return text


def _facts(meta: Mapping[str, Any]) -> str:
    lines = [f"- kind: {meta['kind']}", f"- subject: {meta['subject']}"]
    if "points" in meta:
        lines.append(f"- points: {meta['points']}")
    return "\n".join(lines)


def _evidence(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {"name": "figure_metadata", "arguments": {}, "result": dict(meta)}
