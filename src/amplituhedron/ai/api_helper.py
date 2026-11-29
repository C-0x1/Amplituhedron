"""API help: search over public names, and answers that name only real functions.

find_function ranks the public modules, functions and classes by the first paragraph of their
docstrings, with BM25, and needs no model. how_do_i asks the model a question with the best
candidates as evidence. The model's list of functions is kept only where each name is a public
function or class of the package; any other name is removed with a warning. A name in backticks in
the answer that is not in the package is replaced by a plain note.

Examples
--------
>>> find_function("count positroid cells", top_k=3)[0][0].endswith("count_cells")
True
"""

from __future__ import annotations

import functools
from dataclasses import replace

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.ai.retrieval import BM25Index, Document, api_documents
from amplituhedron.core.errors import ValidationError

__all__ = ["HOW_DO_I_PROMPT", "HOW_DO_I_SCHEMA", "find_function", "how_do_i"]
__features__ = ("AI44",)

HOW_DO_I_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "functions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "functions"],
}
"""The JSON Schema of the answer: a text and the names of the functions it uses."""

HOW_DO_I_PROMPT = register_prompt(
    PromptTemplate(
        "how-do-i",
        "1",
        "Answer the question about the package below using only the candidate names. Name at most three "
        "functions, both in the functions list and in backticks in the answer. Reply with JSON that has the "
        "keys answer and functions.\n\nQuestion: {{question}}\n\nCandidates:\n{{candidates}}",
    )
)
"""The prompt template of :func:`how_do_i`."""

_FEATURE = "AI44"


@functools.cache
def _index() -> BM25Index:
    return BM25Index(api_documents())


@functools.cache
def _known() -> dict[str, Document]:
    known: dict[str, Document] = {}
    for document in api_documents():
        if document.meta.get("object") in ("function", "class"):
            known[document.id] = document
            known.setdefault(document.title, document)
    return known


def find_function(query: str, top_k: int = 5) -> list[tuple[str, float]]:
    """The public names that best match a query, best first, with their BM25 scores.

    Raises
    ------
    ValidationError
        If the query is empty.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("find_function needs a query in words")
    return [(document.id, score) for document, score in _index().search(query, top_k)]


def how_do_i(question: str, client: SupportsComplete | None = None) -> AIResult:
    """Say which public functions answer a question about the package.

    Parameters
    ----------
    question
        The question, in plain words.
    client
        The chat client. ``None`` lists the best candidates and makes no model call.

    Returns
    -------
    AIResult
        With a client, the model's answer; its ``data["functions"]`` holds only names that exist. Each
        removed name is reported in ``warnings``.

    Raises
    ------
    ValidationError
        If the question is empty.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValidationError("how_do_i needs a question in words")
    known = _known()
    candidates = [known[name] for name, _ in find_function(question, top_k=5) if name in known]
    if not candidates:
        return AIResult(
            text="No public function of the package matches this question.",
            label=Label.UNVERIFIED,
            feature=_FEATURE,
        )
    ids = [document.id for document in candidates]
    if client is None:
        text = "The closest public names are: " + ", ".join(f"`{name}`" for name in ids) + "."
        return AIResult(
            text=text,
            label=Label.CITED,
            citations=ids,
            feature=_FEATURE,
            data={"functions": ids},
        )
    lines = [f"- {document.id}: {document.text}" for document in candidates]
    reply = run_copilot(
        _FEATURE,
        HOW_DO_I_PROMPT.name,
        {"question": question.strip(), "candidates": "\n".join(lines)},
        client=client,
        schema=HOW_DO_I_SCHEMA,
        citations_from=ids,
    )
    data = reply.data or {}
    kept: list[str] = []
    stripped: list[str] = []
    for name in data.get("functions", []):
        if name in known and name not in kept:
            kept.append(name)
        elif name not in known:
            stripped.append(name)
    text = str(data.get("answer", reply.text))
    for name in stripped:
        text = text.replace(f"`{name}`", "(a name that is not in the library)")
    warnings = list(reply.warnings)
    warnings += [f"removed {name!r}: it is not a public function of the package" for name in stripped]
    return replace(reply, text=text, warnings=warnings, data={"functions": kept})
