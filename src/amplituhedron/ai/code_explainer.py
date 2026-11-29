"""Explanations of the laboratory's own functions, built from facts that the code itself declares.

The facts of a function are read by introspection: its signature, the sections of its
docstring, the reference keys it cites, the result statuses its source declares, and the
statements of the catalogue that name it as their implementation. :func:`mathematics_of`
returns these facts as data. :func:`explain_function` turns them into an explanation. Without a
client the explanation is a fixed rendering of the facts. With a client the model writes it
from the same facts and may cite only the keys found for the function.

Examples
--------
>>> from amplituhedron.positroids.from_matrix import cell_of
>>> facts = mathematics_of(cell_of)
>>> [statement["id"] for statement in facts["statements"]]
['def.positroid-cell']
>>> "Postnikov2006" in facts["references"]
True
"""

from __future__ import annotations

import inspect
import re
import sys
from collections.abc import Callable
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.guardrails import catalogue_keys, grade
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.research.references import load_references
from amplituhedron.research.theorems import load_statements

__all__ = ["EXPLAIN_FUNCTION_PROMPT", "explain_function", "mathematics_of"]
__features__ = ("AI49",)

_FEATURE = "AI49"
_STATUS = re.compile(r"\bStatus\.([A-Z_]+)\b")
_UNDERLINE = re.compile(r"-{3,}")

EXPLAIN_FUNCTION_PROMPT = register_prompt(
    PromptTemplate(
        "explain-function",
        "1",
        "Explain the function below to a researcher in one short paragraph: what it computes, what its "
        "result status means, and which mathematics it rests on. Use only the facts, and cite only the "
        "keys listed in them, in square brackets.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of :func:`explain_function`."""


def mathematics_of(function: Callable[..., Any]) -> dict[str, Any]:
    """The mathematics that a function declares: statements, references and result statuses.

    Parameters
    ----------
    function
        Any function or class. Functions of the package give the richest answer.

    Returns
    -------
    dict
        ``function`` (the qualified name), ``signature``, ``summary`` (the first paragraph of
        the docstring), ``sections`` (the names of the docstring sections), ``statements``
        (the catalogue statements that name the function as their implementation, each with
        ``id``, ``kind``, ``name``, ``statement`` and ``status``), ``references`` (reference
        keys cited by the docstrings of the function and its module, and by those statements)
        and ``status`` (the result statuses that the source of the function mentions).

    Raises
    ------
    ValidationError
        If the argument is not callable.
    """
    if not callable(function):
        raise ValidationError("a function or a class is needed")
    module = getattr(function, "__module__", None) or ""
    qualname = getattr(function, "__qualname__", None) or type(function).__name__
    name = f"{module}.{qualname}" if module else qualname
    doc = inspect.getdoc(function) or ""
    sections = _sections(doc)
    statements = [statement for statement in load_statements() if name in statement.implemented_by]
    module_doc = inspect.getdoc(sys.modules.get(module)) or ""
    references = _cited(f"{doc}\n{module_doc}")
    for statement in statements:
        references += [key for key in statement.references if key not in references]
    return {
        "function": name,
        "signature": _signature(function),
        "summary": sections.get("Summary", ""),
        "sections": [title for title in sections if title != "Summary"],
        "statements": [
            {
                "id": statement.id,
                "kind": statement.kind,
                "name": statement.name,
                "statement": statement.statement,
                "status": statement.status,
            }
            for statement in statements
        ],
        "references": references,
        "status": _statuses(function),
    }


def explain_function(function: Callable[..., Any], client: SupportsComplete | None = None) -> AIResult:
    """Explain a function from its signature, its docstring, its references and its status.

    Parameters
    ----------
    function
        Any function or class.
    client
        The chat client. ``None`` returns a fixed rendering of the facts and makes no model call.

    Returns
    -------
    AIResult
        The explanation. Its evidence is the record of facts from :func:`mathematics_of`, and
        its citations are reference keys and statement identifiers found for the function.

    Raises
    ------
    ValidationError
        If the argument is not callable.
    """
    facts = mathematics_of(function)
    lines = _fact_lines(facts)
    evidence = [{"name": "mathematics_of", "arguments": {"function": facts["function"]}, "result": facts}]
    citable = [*facts["references"], *[statement["id"] for statement in facts["statements"]]]
    if client is None:
        text = "\n".join(lines)
        label = grade(text, evidence, citable, catalogue_keys())
        return AIResult(
            text=text,
            label=label,
            evidence=evidence,
            citations=citable,
            feature=_FEATURE,
            data=facts,
        )
    return run_copilot(
        _FEATURE,
        EXPLAIN_FUNCTION_PROMPT.name,
        {"facts": "\n".join(lines)},
        client=client,
        evidence=evidence,
        citations_from=citable,
    )


def _signature(function: Any) -> str:
    for evaluate in (True, False):
        try:
            return str(inspect.signature(function, eval_str=evaluate))
        except Exception:  # an annotation that cannot be evaluated, or no signature at all
            continue
    return "(...)"


def _sections(doc: str) -> dict[str, str]:
    """Split a numpydoc docstring into its summary and its underlined sections."""
    lines = doc.splitlines()
    sections: dict[str, list[str]] = {"Summary": []}
    current = "Summary"
    in_summary = True
    for index, line in enumerate(lines):
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if line.strip() and _UNDERLINE.fullmatch(following):
            current = line.strip()
            sections[current] = []
            continue
        if _UNDERLINE.fullmatch(line.strip()) and current != "Summary" and not sections[current]:
            continue
        if current == "Summary":
            if not line.strip() and sections["Summary"]:
                in_summary = False
            if not in_summary:
                continue
        sections[current].append(line)
    return {title: " ".join(" ".join(body).split()) for title, body in sections.items()}


def _cited(text: str) -> list[str]:
    return [
        reference.key
        for reference in load_references()
        if re.search(rf"\b{re.escape(reference.key)}\b", text)
    ]


def _statuses(function: Any) -> list[str]:
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        return []
    known = {status.name: status.value for status in Status}
    found = {known[name] for name in _STATUS.findall(source) if name in known}
    return sorted(found)


def _fact_lines(facts: dict[str, Any]) -> list[str]:
    lines = [f"- function: {facts['function']}{facts['signature']}"]
    if facts["summary"]:
        lines.append(f"- summary: {facts['summary']}")
    if facts["sections"]:
        lines.append(f"- documented sections: {', '.join(facts['sections'])}")
    status = ", ".join(facts["status"]) if facts["status"] else "none declared in the source"
    lines.append(f"- result status: {status}")
    for statement in facts["statements"]:
        lines.append(
            f"- implements [{statement['id']}] ({statement['kind']}, {statement['status']}): "
            f"{statement['name']}"
        )
    if facts["references"]:
        lines.append("- references: " + ", ".join(f"[{key}]" for key in facts["references"]))
    return lines
