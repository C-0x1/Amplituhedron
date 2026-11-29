"""Identity checks: exact arithmetic decides, and a model is used only to read LaTeX.

A plain statement such as ``(x+1)**2 == x**2 + 2*x + 1`` is read here without a model. A walker over the
syntax tree
turns each side into a sympy expression and accepts only names, integers, parentheses, the operators + - * /
and **
with a small exponent. The two sides are then checked by
:func:`~amplituhedron.numerical.sym2num.verify_identity`. A
LaTeX statement is first turned by the model into a JSON object with ``lhs``, ``rhs`` and ``variables``, and
the same
code then checks the result, so the model never decides whether an identity holds. The label is VERIFIED
only when
every sample point was checked in exact arithmetic and all of them agreed.

Examples
--------
>>> check_identity("(x+1)**2 == x**2 + 2*x + 1").label.value
'verified-by-computation'
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from typing import Any

import sympy

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.messages import Usage
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.numerical.sym2num import verify_identity

__all__ = ["IDENTITY_PARSE_PROMPT", "IDENTITY_PARSE_SCHEMA", "check_identity", "parse_expression"]
__features__ = ("AI36",)

_FEATURE = "AI36"
_MAX_EXPONENT = 64
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

IDENTITY_PARSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "lhs": {"type": "string"},
        "rhs": {"type": "string"},
        "variables": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["lhs", "rhs", "variables"],
}
"""The JSON Schema of the model's reading of a LaTeX identity."""

IDENTITY_PARSE_PROMPT = register_prompt(
    PromptTemplate(
        "parse-identity",
        "1",
        "Read the LaTeX identity below as JSON with the keys lhs and rhs, each a Python expression that uses "
        "only "
        "names, integers, parentheses, the operators + - * / and **, and the key variables, a list of the "
        "variable "
        "names. Do not simplify the identity and do not decide whether it holds.\n\nIdentity: {{statement}}",
    )
)
"""The prompt template that reads LaTeX into the JSON form."""


def check_identity(
    statement: str,
    variables: Sequence[str] | None = None,
    client: SupportsComplete | None = None,
) -> AIResult:
    """Check an identity ``lhs == rhs`` at sample points in exact arithmetic.

    Parameters
    ----------
    statement
        A plain statement such as ``"x**2 - 1 == (x - 1)*(x + 1)"``, or a LaTeX statement that the model
        reads.
    variables
        The variable names. ``None`` takes every name that occurs in the statement.
    client
        The chat client, used only for a LaTeX statement; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        VERIFIED only when every sample point agreed in exact arithmetic. A failed identity returns the first
        counterexample in ``data``. A statement that cannot be read returns UNVERIFIED with a warning.

    Raises
    ------
    ValidationError
        If the statement is empty.
    """
    if not isinstance(statement, str) or not statement.strip():
        raise ValidationError("check_identity needs a statement")
    text = statement.strip()
    usage, model, provider = Usage(), "", ""
    try:
        names: list[str] | None
        if _is_latex(text):
            reply = run_copilot(
                _FEATURE,
                IDENTITY_PARSE_PROMPT.name,
                {"statement": text},
                client=client,
                schema=IDENTITY_PARSE_SCHEMA,
            )
            usage, model, provider = reply.usage, reply.model, reply.provider
            data = reply.data or {}
            lhs_text, rhs_text = str(data.get("lhs", "")), str(data.get("rhs", ""))
            names = list(variables) if variables is not None else [str(n) for n in data.get("variables", [])]
        else:
            lhs_text, rhs_text = _split(text)
            names = list(variables) if variables is not None else None
        lhs, rhs, symbols = _parsed(lhs_text, rhs_text, names)
    except ValidationError as exc:
        return AIResult(
            text=f"The identity could not be read: {exc}.",
            label=Label.UNVERIFIED,
            usage=usage,
            model=model,
            provider=provider,
            feature=_FEATURE,
            warnings=[str(exc)],
            data={"holds": None},
        )
    report = verify_identity(lhs, rhs, symbols)
    value = report.value
    holds = bool(value.get("holds"))
    checked = value.get("checked")
    evidence = [
        {
            "name": "verify_identity",
            "arguments": {
                "lhs": lhs_text,
                "rhs": rhs_text,
                "variables": [str(symbol) for symbol in symbols],
            },
            "result": dict(value),
        }
    ]
    if holds and report.status is Status.EXACT:
        label = Label.VERIFIED
        message = f"The identity holds at {checked} sample points, each checked in exact rational arithmetic."
    elif holds:
        label = Label.UNVERIFIED
        message = f"The identity agrees at {checked} sample points only numerically, so it is not verified."
    else:
        label = Label.UNVERIFIED
        message = (
            f"The identity does not hold. At {_point_text(value.get('counterexample'))} the two sides differ."
        )
    return AIResult(
        text=message,
        label=label,
        evidence=evidence,
        usage=usage,
        model=model,
        provider=provider,
        feature=_FEATURE,
        data={"holds": holds, "checked": checked, "counterexample": value.get("counterexample")},
    )


def parse_expression(text: str, variables: Sequence[str] | None = None) -> sympy.Expr:
    """Read a plain arithmetic expression into sympy, without ``eval``.

    Only names, integers, parentheses and the operators ``+ - * /`` and ``**`` (with a small
    constant exponent) are accepted.

    Parameters
    ----------
    text
        The expression, for example ``"(x + 1)**2 / 3"``.
    variables
        The names that may occur. ``None`` accepts every name.

    Raises
    ------
    ValidationError
        If the text is not such an expression, or uses a name outside ``variables``.

    Examples
    --------
    >>> parse_expression("(x + 1)**2 / 3")
    (x + 1)**2/3
    """
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("an expression is needed")
    symbols: dict[str, sympy.Symbol] = {}
    for name in variables or []:
        if not _NAME.fullmatch(name):
            raise ValidationError(f"{name!r} is not a variable name")
        symbols[name] = sympy.Symbol(name)
    return _expression(text, symbols, variables is not None)


def _is_latex(text: str) -> bool:
    return any(marker in text for marker in ("\\", "$"))


def _split(text: str) -> tuple[str, str]:
    parts = text.split("==")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValidationError("an identity has the form left == right")
    return parts[0], parts[1]


def _point_text(point: Any) -> str:
    if not isinstance(point, dict) or not point:
        return "a sample point"
    return ", ".join(f"{name} = {value}" for name, value in point.items())


def _parsed(
    lhs_text: str, rhs_text: str, names: Sequence[str] | None
) -> tuple[sympy.Expr, sympy.Expr, list[sympy.Symbol]]:
    symbols: dict[str, sympy.Symbol] = {}
    for name in names or []:
        if not _NAME.fullmatch(name):
            raise ValidationError(f"{name!r} is not a variable name")
        symbols[name] = sympy.Symbol(name)
    closed = names is not None
    lhs = _expression(lhs_text, symbols, closed)
    rhs = _expression(rhs_text, symbols, closed)
    return lhs, rhs, [symbols[name] for name in sorted(symbols)]


def _expression(text: str, symbols: dict[str, sympy.Symbol], closed: bool) -> sympy.Expr:
    source = text.strip()
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValidationError(f"{source!r} is not an expression") from exc
    return _build(tree.body, symbols, closed)


def _build(node: ast.AST, symbols: dict[str, sympy.Symbol], closed: bool) -> sympy.Expr:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValidationError("only integer constants are allowed in an exact identity")
        return sympy.Integer(node.value)
    if isinstance(node, ast.Name):
        if node.id not in symbols:
            if closed:
                raise ValidationError(f"the variable {node.id!r} is not in the list of variables")
            symbols[node.id] = sympy.Symbol(node.id)
        return symbols[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _build(node.operand, symbols, closed)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            if not (
                isinstance(exponent, ast.Constant)
                and isinstance(exponent.value, int)
                and not isinstance(exponent.value, bool)
                and 0 <= exponent.value <= _MAX_EXPONENT
            ):
                raise ValidationError(f"the exponent must be an integer from 0 to {_MAX_EXPONENT}")
            return _build(node.left, symbols, closed) ** exponent.value
        left = _build(node.left, symbols, closed)
        right = _build(node.right, symbols, closed)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if isinstance(node.right, ast.Constant) and node.right.value == 0:
                raise ValidationError("division by the constant zero is not allowed")
            return left / right
    raise ValidationError("the expression uses an operator or form that is not allowed")
