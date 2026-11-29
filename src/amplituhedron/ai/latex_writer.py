r"""LaTeX writing with a balance check, one repair round and a label that does not overstate the output.

:func:`write_latex` asks the model for LaTeX of the kind ``"equation"``, ``"paragraph"`` or ``"table"``.
The reply must pass :func:`~amplituhedron.interop.latex.balanced`; if it does not, one repair round is
attempted. When the repaired reply is still unbalanced, the result keeps its text but is labelled
``unverified`` with a warning. :func:`lint_latex` reports further problems that do not block a result:
unclosed inline dollars, unpaired ``\left`` and ``\right``, and Unicode subscripts, which the common LaTeX
fonts do not render.

Examples
--------
>>> lint_latex(r"\frac{1}{2")
['braces or environments do not pair up']
>>> lint_latex(r"$x^{2} + \left( y \right)$")
[]
"""

from __future__ import annotations

import re
from dataclasses import replace

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.interop.latex import balanced

__all__ = ["KINDS", "REPAIR_PROMPT", "WRITER_PROMPT", "lint_latex", "write_latex"]
__features__ = ("AI26",)

KINDS: tuple[str, ...] = ("equation", "paragraph", "table")
"""The kinds of LaTeX that :func:`write_latex` can ask for."""

WRITER_PROMPT = register_prompt(
    PromptTemplate(
        "latex-writer",
        "1",
        "Write LaTeX of kind {{kind}} for the content below. Return only the LaTeX code, with every brace "
        "and "
        "every environment closed. Do not use Unicode subscripts or superscripts.\n\nContent:\n{{content}}",
    )
)
"""The prompt template that asks for LaTeX."""

REPAIR_PROMPT = register_prompt(
    PromptTemplate(
        "latex-repair",
        "1",
        "The LaTeX below, of kind {{kind}}, has unbalanced braces or environments. Return the corrected "
        "LaTeX only, with the same content.\n\nLaTeX:\n{{broken}}",
    )
)
"""The prompt template that asks for one repair of unbalanced LaTeX."""

_FEATURE = "AI26"
_UNICODE_SCRIPTS = re.compile(r"[\u2070-\u209c]")
_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")
_LEFT = re.compile(r"\\left\b")
_RIGHT = re.compile(r"\\right\b")


def lint_latex(text: str) -> list[str]:
    r"""The problems of a piece of LaTeX that a reader would notice, one message each.

    Parameters
    ----------
    text
        The LaTeX to check.

    Returns
    -------
    list of str
        An empty list when no problem was found.

    Examples
    --------
    >>> lint_latex(r"\left( x \right]")
    []
    >>> lint_latex("x_2 = \u2082")
    ['Unicode subscripts or superscripts; write _ or ^ instead']
    """
    problems: list[str] = []
    if not balanced(text):
        problems.append("braces or environments do not pair up")
    if len(_UNESCAPED_DOLLAR.findall(text)) % 2:
        problems.append("an inline dollar sign is not closed")
    lefts, rights = len(_LEFT.findall(text)), len(_RIGHT.findall(text))
    if lefts != rights:
        problems.append(f"\\left appears {lefts} times and \\right {rights} times")
    if _UNICODE_SCRIPTS.search(text):
        problems.append("Unicode subscripts or superscripts; write _ or ^ instead")
    return problems


def _with_lint(result: AIResult) -> AIResult:
    return replace(result, warnings=[*result.warnings, *lint_latex(result.text)])


def write_latex(
    result_or_text: AIResult | str, kind: str = "equation", client: SupportsComplete | None = None
) -> AIResult:
    r"""Write the LaTeX for a piece of text or a result, then check that it balances.

    Parameters
    ----------
    result_or_text
        The content: a string, or an assistant result whose text and evidence are used.
    kind
        One of :data:`KINDS`: ``"equation"``, ``"paragraph"`` or ``"table"``.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The LaTeX. Its label is ``unverified`` when the output is still unbalanced after one repair round.

    Raises
    ------
    ValidationError
        If the kind is unknown, or the content is neither text nor a result, or it is empty.
    """
    if kind not in KINDS:
        raise ValidationError(f"kind must be one of {KINDS}, not {kind!r}")
    if isinstance(result_or_text, AIResult):
        content, evidence = result_or_text.text, list(result_or_text.evidence)
    elif isinstance(result_or_text, str):
        content, evidence = result_or_text, []
    else:
        raise ValidationError("write_latex needs a string or an assistant result")
    if not content.strip():
        raise ValidationError("write_latex needs content to write")
    first = run_copilot(
        _FEATURE, WRITER_PROMPT.name, {"kind": kind, "content": content}, client=client, evidence=evidence
    )
    if balanced(first.text):
        return _with_lint(first)
    repaired = run_copilot(
        _FEATURE, REPAIR_PROMPT.name, {"kind": kind, "broken": first.text}, client=client, evidence=evidence
    )
    if balanced(repaired.text):
        return _with_lint(
            replace(repaired, warnings=[*repaired.warnings, "one repair round balanced the LaTeX"])
        )
    return replace(
        repaired,
        label=Label.UNVERIFIED,
        warnings=[*repaired.warnings, "the LaTeX is still unbalanced after one repair round"],
    )
