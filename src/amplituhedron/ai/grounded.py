"""Answers grounded in retrieved passages, with citations that are checked against what was retrieved.

:func:`answer_with_citations` retrieves the passages that match a question, shows them to the model with
their keys and asks for an answer that cites those keys in square brackets. The reply is then checked: a
cited key that is not among the retrieved passages is removed from the text and reported in a warning, so
that an invented reference can never reach the reader as a citation. When no passage matches the question
at all, no model is called and the answer is the fixed sentence :data:`NO_ANSWER`.

A citation is a key in square brackets, alone or with further keys or a locator: ``[Postnikov2006]``,
``[Postnikov2006, Oh2011]``, ``[Postnikov2006, Theorem 6.5]``. Mathematical brackets such as ``[n]``,
``[0, 1]`` or ``[n-1]`` and Markdown links are not citations.

Examples
--------
>>> extract_citations("Positroids are due to [Postnikov2006, Section 3]; see also [Oh2011] and the set [n].")
['Postnikov2006', 'Oh2011']
>>> strip_unknown_citations("Proved in [Postnikov2006] and [Fake2020].", {"Postnikov2006"})
('Proved in [Postnikov2006] and.', ['Postnikov2006'], ['Fake2020'])
"""

from __future__ import annotations

import re
from collections.abc import Collection

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.guardrails import enforce, grade
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.messages import system, user
from amplituhedron.ai.prompts import LAB_ASSISTANT, PromptTemplate, get_prompt, register_prompt
from amplituhedron.ai.retrieval import BM25Index, Document, default_index
from amplituhedron.core.errors import ValidationError

__all__ = [
    "GROUNDED_PROMPT",
    "NO_ANSWER",
    "answer_with_citations",
    "extract_citations",
    "strip_unknown_citations",
]

__features__ = ("AI20",)

NO_ANSWER = "The reference database does not contain an answer to this question."
"""The fixed reply when no passage matches a question."""

GROUNDED_PROMPT = register_prompt(
    PromptTemplate(
        "grounded-answer",
        "1",
        "Answer the question using only the passages below. After each statement, cite the key of the "
        "passage that supports it in square brackets, for example [{{example_key}}]. Cite only keys that "
        "are listed below and do not use any other source. If the passages do not answer the question, "
        "reply with exactly this sentence: {{no_answer}}\n\n"
        "Passages:\n{{passages}}\n\n"
        "Question: {{question}}",
    )
)
"""The prompt template of :func:`answer_with_citations`."""

_FEATURE = "AI20"
_PASSAGE_CHARS = 700
_GROUP = re.compile(r"([ \t]?)\[([^\[\]\n]{1,300})\](?!\()")
_KEY = re.compile(r"[A-Za-z]{2,}[\w.#/-]*")
_KEY_MARK = re.compile(r"[\d.#]")


def extract_citations(text: str, known: Collection[str] = ()) -> list[str]:
    """The keys cited in ``text``, each once, in order of first appearance.

    Parameters
    ----------
    text
        The text to read.
    known
        Keys that are always recognised, whatever they look like. Other bracket contents count as keys
        when they start with two letters, contain no spaces and contain a digit, a dot or ``#``.
    """
    found: list[str] = []
    for match in _GROUP.finditer(str(text)):
        for _, key in _parts(match.group(2), known):
            if key is not None and key not in found:
                found.append(key)
    return found


def strip_unknown_citations(text: str, known: Collection[str]) -> tuple[str, list[str], list[str]]:
    """Remove the citations whose key is not in ``known``.

    Returns
    -------
    tuple
        The cleaned text, the cited keys that were kept and the keys that were removed. A bracket that
        loses all of its keys is removed together with its locator.
    """
    kept: list[str] = []
    removed: list[str] = []

    def clean(match: re.Match[str]) -> str:
        parts = _parts(match.group(2), known)
        keys = [key for _, key in parts if key is not None]
        if not keys:
            return match.group(0)
        for key in keys:
            target = kept if key in known else removed
            if key not in target:
                target.append(key)
        if not any(key in known for key in keys):
            return ""
        remaining = [part for part, key in parts if key is None or key in known]
        return f"{match.group(1)}[{', '.join(remaining)}]"

    return _GROUP.sub(clean, str(text)), kept, removed


def answer_with_citations(
    client: SupportsComplete,
    question: str,
    index: BM25Index | None = None,
    top_k: int = 5,
) -> AIResult:
    """Answer a question from retrieved passages and check the citations of the answer.

    Parameters
    ----------
    client
        Anything with a ``complete`` method.
    question
        The question to answer.
    index
        Where to search; ``None`` uses :func:`~amplituhedron.ai.retrieval.default_index`.
    top_k
        How many passages to show to the model at most.

    Returns
    -------
    AIResult
        Labelled ``cited`` when the answer cites at least one retrieved passage and nothing else, otherwise
        ``unverified``. The retrieved passages are listed as evidence of kind ``"passage"``. Numbers in the
        answer are reported in a warning, because a citation is not a computation.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValidationError("the question must be a non-empty string")
    hits = (index if index is not None else default_index()).search(question, top_k)
    if not hits:
        warning = "no passage of the index matches the question; no model was called"
        return AIResult(NO_ANSWER, Label.UNVERIFIED, feature=_FEATURE, warnings=[warning])
    keys = [document.id for document, _ in hits]
    prompt = GROUNDED_PROMPT.render(
        example_key=keys[0],
        no_answer=NO_ANSWER,
        passages="\n".join(_passage_line(document) for document, _ in hits),
        question=question.strip(),
    )
    response = client.complete([system(get_prompt(LAB_ASSISTANT).render()), user(prompt)])
    text, cited, removed = strip_unknown_citations(response.text, keys)
    warnings = [f"unknown citation removed: {key}" for key in removed]
    if not cited and text.strip() != NO_ANSWER:
        warnings.append("the answer cites none of the retrieved passages")
    evidence = [
        {
            "kind": "passage",
            "name": document.id,
            "title": document.title,
            "document_kind": document.kind,
            "score": round(score, 4),
        }
        for document, score in hits
    ]
    result = AIResult(
        text=text,
        label=grade(text, evidence, cited, known_keys=keys),
        evidence=evidence,
        citations=cited,
        usage=response.usage,
        model=response.model,
        provider=response.provider,
        feature=_FEATURE,
        warnings=warnings,
    )
    return enforce(result, known_keys=keys)


def _parts(content: str, known: Collection[str]) -> list[tuple[str, str | None]]:
    """Split the content of a bracket at commas and semicolons into ``(text, key or None)`` pairs.

    A part is a key by itself, or a key followed by a locator as in ``Postnikov2006 Theorem 6.5``.
    """
    parts: list[tuple[str, str | None]] = []
    for raw in re.split(r"[,;]", content):
        part = raw.strip()
        if not part:
            continue
        head = part.split()[0]
        key = part if _is_key(part, known) else head if _is_key(head, known) else None
        parts.append((part, key))
    return parts


def _is_key(part: str, known: Collection[str]) -> bool:
    return part in known or bool(_KEY.fullmatch(part) and _KEY_MARK.search(part))


def _passage_line(document: Document) -> str:
    text = " ".join(document.text.split())
    if len(text) > _PASSAGE_CHARS:
        text = text[: _PASSAGE_CHARS - 3].rstrip() + "..."
    title = "" if document.title == document.id else f" {document.title}:"
    return f"[{document.id}] ({document.kind}){title} {text}"
