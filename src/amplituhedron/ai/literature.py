"""Literature help grounded in the reference database: cited answers, related work and reading lists.

:func:`literature_answer` answers a question from the reference and statement catalogues, and every citation
in the answer must be a key of a retrieved passage. :func:`related_work` ranks references by how well their
titles and topics match a topic, with no model call. :func:`reading_list` asks the model to order the best
candidates, then keeps only the keys that exist in the reference database; every other key is dropped with a
warning.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> [ref.key for ref in related_work("plabic graphs")][:1]
['Postnikov2006']
>>> reading_list("plabic graphs", client=mock_client(['{"items": []}'])).feature
'AI31'
"""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache
from typing import Any

from amplituhedron.ai.client import SupportsComplete, get_client
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.grounded import answer_with_citations
from amplituhedron.ai.guardrails import enforce, grade
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.ai.retrieval import BM25Index, Document, reference_documents, statement_documents
from amplituhedron.core.errors import ValidationError
from amplituhedron.research.references import Reference, get_reference, load_references

__all__ = [
    "READING_PROMPT",
    "READING_SCHEMA",
    "literature_answer",
    "reading_list",
    "related_work",
]
__features__ = ("AI30", "AI31")

READING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["key", "reason"],
            },
        }
    },
    "required": ["items"],
}
"""The JSON Schema of a reading list: keys with one-line reasons, in reading order."""

READING_PROMPT = register_prompt(
    PromptTemplate(
        "reading-list",
        "1",
        "Choose the references from the candidates below that best support a reading list on the topic, "
        "most basic first. Use only the keys of the candidates. Give each a one-line reason that contains no "
        "numbers. Reply with JSON in the field items.\n\nTopic: {{topic}}\nCandidates:\n{{candidates}}",
    )
)
"""The prompt template of :func:`reading_list`."""

_LITERATURE_FEATURE = "AI30"
_READING_FEATURE = "AI31"


@lru_cache(maxsize=1)
def _literature_index() -> BM25Index:
    return BM25Index([*reference_documents(), *statement_documents()])


def _topic_documents() -> list[Document]:
    """One document per reference; curated topic tags are repeated so that they outweigh title words."""
    documents = []
    for ref in load_references():
        tags = ". ".join(ref.tags)
        text = f"{tags}. {tags}. {tags}. {ref.venue}."
        documents.append(
            Document(ref.key, ref.title, text, "reference", {"year": ref.year, "tags": list(ref.tags)})
        )
    return documents


@lru_cache(maxsize=1)
def _reference_index() -> BM25Index:
    return BM25Index(_topic_documents())


def _topic_text(topic_or_object: Any) -> str:
    if isinstance(topic_or_object, str):
        text = topic_or_object.strip()
    else:
        name = (
            topic_or_object.__name__ if isinstance(topic_or_object, type) else type(topic_or_object).__name__
        )
        text = " ".join(re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)).lower()
    if not text:
        raise ValidationError("related_work needs a topic or an object with a name")
    return text


def literature_answer(question: str, client: SupportsComplete | None = None) -> AIResult:
    """Answer a question from the reference and statement catalogues, with checked citations.

    Parameters
    ----------
    question
        The question in plain words.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The answer. Citations to keys that were not retrieved are removed with a warning. When no passage
        matches, the answer is the fixed sentence of the grounded answerer and no model is called.

    Raises
    ------
    ValidationError
        If the question is empty.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValidationError("literature_answer needs a question in words")
    active = client if client is not None else get_client()
    result = answer_with_citations(active, question.strip(), index=_literature_index())
    return replace(result, feature=_LITERATURE_FEATURE)


def related_work(topic_or_object: Any, top_k: int = 5) -> list[Reference]:
    """The references that best match a topic or the name of an object, best first, without a model call.

    Parameters
    ----------
    topic_or_object
        A topic such as ``"plabic graphs"``, or any object; the words of its class name are used then.
    top_k
        The largest number of references returned.

    Returns
    -------
    list of Reference
        The best matches with a positive score. A topic that matches nothing gives an empty list.

    Raises
    ------
    ValidationError
        If ``top_k`` is below 1 or the topic is empty.
    """
    if top_k < 1:
        raise ValidationError("top_k must be at least 1")
    hits = _reference_index().search(_topic_text(topic_or_object), top_k=top_k)
    return [get_reference(document.id) for document, _score in hits]


def reading_list(topic: str, client: SupportsComplete | None = None) -> AIResult:
    """An ordered reading list on a topic, in which every item is a key of the reference database.

    Parameters
    ----------
    topic
        The topic, for example ``"plabic graphs"``.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The list, with one cited line per item. Its ``data`` holds the items as records ``{"key", "reason"}``.
        Keys that are not in the reference database are dropped with a warning.

    Raises
    ------
    ValidationError
        If the topic is empty.
    """
    query = _topic_text(topic)
    candidates = related_work(query, top_k=8)
    if not candidates:
        return AIResult(
            text="No reference in the database matches this topic.",
            label=Label.UNVERIFIED,
            feature=_READING_FEATURE,
            warnings=["no reference matches the topic"],
        )
    evidence = [
        {
            "name": "related_work",
            "arguments": {"topic": query},
            "result": [{"key": ref.key, "title": ref.title, "year": ref.year} for ref in candidates],
        }
    ]
    listing = "\n".join(f"- {ref.key}: {ref.title} ({ref.year})" for ref in candidates)
    run = run_copilot(
        _READING_FEATURE,
        READING_PROMPT.name,
        {"topic": query, "candidates": listing},
        client=client,
        evidence=evidence,
        schema=READING_SCHEMA,
    )
    known = frozenset(ref.key for ref in load_references())
    items: list[dict[str, str]] = []
    warnings = list(run.warnings)
    for proposal in (run.data or {}).get("items", []):
        key = str(proposal["key"]).strip()
        if key not in known:
            warnings.append(f"unknown key dropped: {key}")
            continue
        if any(item["key"] == key for item in items):
            continue
        items.append({"key": key, "reason": str(proposal["reason"]).strip()})
    lines = [f"{number}. [{item['key']}] {item['reason']}" for number, item in enumerate(items, 1)]
    text = "\n".join(lines) or "No listed reference fits the topic."
    citations = [item["key"] for item in items]
    result = AIResult(
        text=text,
        label=grade(text, [], citations, known_keys=known),
        evidence=evidence,
        citations=citations,
        usage=run.usage,
        model=run.model,
        provider=run.provider,
        feature=_READING_FEATURE,
        warnings=warnings,
        data={"items": items},
    )
    return enforce(result, known_keys=known)
