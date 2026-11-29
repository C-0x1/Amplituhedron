"""Translation into computer-algebra systems: exact for laboratory objects, checked for free text.

:func:`translate` has two routes. Laboratory objects (matrices, subsets, affine permutations,
fractions and sympy expressions) and plain arithmetic expressions written as text go through
:mod:`amplituhedron.interop.cas` exactly, without a model. Any other text is translated by the
model. For Mathematica, the model's code must parse and survive
:func:`~amplituhedron.interop.cas.mathematica_roundtrip`; the outcome is recorded in ``data``.

A translation of free text is labelled UNVERIFIED on both outcomes. The round trip shows that
the code is valid Mathematica that reads back as a stable expression. It cannot show that the
code means what the text meant, so the expression it reads back as is reported for the reader
to compare.

Examples
--------
>>> translate([[1, 2], [3, 4]], "mathematica").text
'{{1, 2}, {3, 4}}'
>>> translate("(x + 1)**2", "mathematica").text
'(x + 1)^2'
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import sympy

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.identity_checker import parse_expression
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import AmplituhedronError, ValidationError
from amplituhedron.interop.cas import SYSTEMS, mathematica_roundtrip, to_macaulay2, to_mathematica, to_sage

__all__ = ["CAS_TRANSLATE_PROMPT", "translate"]
__features__ = ("AI52",)

_FEATURE = "AI52"
_WRITERS = {"mathematica": to_mathematica, "macaulay2": to_macaulay2, "sage": to_sage}
_FENCE = re.compile(r"```[A-Za-z0-9]*\s*\n(.*?)```", re.DOTALL)
_SHOWN = 200

CAS_TRANSLATE_PROMPT = register_prompt(
    PromptTemplate(
        "cas-translate",
        "1",
        "Translate the mathematics below into {{target}} source code. Reply with the code only, with no "
        "explanation.\n\nInput: {{text}}",
    )
)
"""The prompt template that asks the model to translate free text."""


def translate(
    obj_or_text: Any,
    target: str = "mathematica",
    client: SupportsComplete | None = None,
) -> AIResult:
    """Source code for Mathematica, Macaulay2 or Sage.

    Parameters
    ----------
    obj_or_text
        A laboratory object, a plain arithmetic expression as text, or free text.
    target
        ``"mathematica"``, ``"macaulay2"`` or ``"sage"``.
    client
        The chat client, used only for free text; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The code as ``text``. For an object or a plain expression the code comes from
        :mod:`amplituhedron.interop.cas`, the label is VERIFIED and ``data["route"]`` is
        ``"exact"``. For free text ``data["route"]`` is ``"model"``, the label is UNVERIFIED,
        ``data["syntax_checked"]`` says whether the Mathematica round trip succeeded, and
        ``data["reads_back_as"]`` holds the expression that the code parses to.

    Raises
    ------
    ValidationError
        If the target is unknown, the text is empty, or an object has no form in the target.
    """
    if target not in SYSTEMS:
        raise ValidationError(f"target must be one of {SYSTEMS}, got {target!r}")
    if not isinstance(obj_or_text, str):
        return _exact(obj_or_text, obj_or_text, target)
    text = obj_or_text.strip()
    if not text:
        raise ValidationError("translate needs an object or some text")
    try:
        expression = parse_expression(text)
    except ValidationError:
        return _by_model(text, target, client)
    return _exact(expression, text, target)


def _exact(obj: Any, shown: Any, target: str) -> AIResult:
    writer = _WRITERS[target]
    code = writer(obj)
    description = str(shown)
    if len(description) > _SHOWN:
        description = description[: _SHOWN - 3] + "..."
    evidence = [{"name": writer.__name__, "arguments": {"object": description}, "result": code}]
    return AIResult(
        text=code,
        label=Label.VERIFIED,
        evidence=evidence,
        feature=_FEATURE,
        data={"route": "exact", "target": target},
    )


def _by_model(text: str, target: str, client: SupportsComplete | None) -> AIResult:
    reply = run_copilot(_FEATURE, CAS_TRANSLATE_PROMPT.name, {"target": target, "text": text}, client=client)
    fenced = _FENCE.search(reply.text)
    code = (fenced.group(1) if fenced else reply.text).strip()
    data: dict[str, Any] = {
        "route": "model",
        "target": target,
        "syntax_checked": False,
        "reads_back_as": None,
    }
    if target != "mathematica":
        note = f"no parser for {target} is available here, so the code was not checked"
    else:
        try:
            parsed = _read_mathematica(code)
        except AmplituhedronError as exc:
            note = f"the code did not survive the Mathematica round trip: {exc}"
        else:
            data["syntax_checked"] = True
            data["reads_back_as"] = str(parsed)
            note = (
                f"the code parses as Mathematica and reads back as {parsed}; whether that is what the "
                "text meant was not checked"
            )
    return replace(reply, text=code, label=Label.UNVERIFIED, warnings=[*reply.warnings, note], data=data)


def _read_mathematica(code: str) -> sympy.Basic:
    try:
        from sympy.parsing.mathematica import parse_mathematica

        parsed = parse_mathematica(code)
    except Exception as exc:  # the parser raises many unrelated error types on malformed input
        raise ValidationError(f"it does not parse ({type(exc).__name__})") from exc
    if not isinstance(parsed, sympy.Basic):
        raise ValidationError("it does not parse to an expression")
    try:
        back = mathematica_roundtrip(parsed)
    except Exception as exc:  # printing or re-parsing can fail for forms sympy cannot write
        raise ValidationError(f"it cannot be written back ({type(exc).__name__})") from exc
    if back != parsed:
        raise ValidationError(f"it reads back as {back}, not as {parsed}")
    return parsed
