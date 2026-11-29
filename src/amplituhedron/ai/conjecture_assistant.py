"""Conjecture proposals from computed tables: every formula is checked on every row, and none is proved.

The model proposes formulas of the form ``COLUMN = EXPRESSION`` for a table of computed rows.
Each formula is read by a restricted walker over Python's syntax tree and built as a sympy expression. It is
never passed to ``eval``, so a model reply cannot run code. The expression is then evaluated on every row. A
formula that holds on every row stays ``open``; one that fails on a row is ``refuted`` with that row as the
counterexample. Nothing is ever marked proved.

Examples
--------
>>> import json
>>> from amplituhedron.ai.mock import mock_client
>>> rows = [{"n": n, "count": 2**n - 1} for n in range(1, 4)]
>>> proposal = {"statement": "Cells of Gr(1, n)", "predicted_formula": "count = 2**n - 1"}
>>> reply = json.dumps({"proposals": [proposal]})
>>> [(c.status, c.statement) for c in propose_conjectures(rows, client=mock_client([reply]))]
[('open', 'Cells of Gr(1, n)')]
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import sympy

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.research.conjectures import Conjecture

__all__ = ["PROPOSAL_PROMPT", "PROPOSAL_SCHEMA", "propose_conjectures"]
__features__ = ("AI27",)

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "parameters": {"type": "array", "items": {"type": "string"}},
                    "predicted_formula": {"type": "string"},
                },
                "required": ["statement", "predicted_formula"],
            },
        }
    },
    "required": ["proposals"],
}
"""The JSON Schema of the model's reply: a list of proposals with a statement and a formula."""

PROPOSAL_PROMPT = register_prompt(
    PromptTemplate(
        "conjecture-proposals",
        "1",
        "Propose {{count}} short conjectures that fit the table below. Each predicted_formula has the form "
        "COLUMN = EXPRESSION, where COLUMN is one column of the table and EXPRESSION uses only the other "
        "columns, integers and the operators + - * / **. Use only the table, and do not claim that any "
        "conjecture is proved. Reply with JSON.\n\nColumns: {{columns}}\nRows:\n{{rows}}",
    )
)
"""The prompt template of :func:`propose_conjectures`."""

_FEATURE = "AI27"
_MAX_EXPONENT = 64
_UNARY = {ast.USub: lambda x: -x, ast.UAdd: lambda x: x}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _check_table(table: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    if not table:
        raise ValidationError("a conjecture needs a table with at least one row")
    columns = tuple(table[0])
    for row in table:
        if tuple(row) != columns:
            raise ValidationError("every row of the table must have the same columns")
        for name, value in row.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValidationError(f"column {name!r} is not an identifier")
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValidationError(f"column {name!r} must hold integers")
    return columns


def _build(node: ast.AST, symbols: Mapping[str, sympy.Symbol]) -> Any:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sympy.Integer(node.value)
    if isinstance(node, ast.Name) and node.id in symbols:
        return symbols[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_build(node.operand, symbols))
    if isinstance(node, ast.BinOp):
        left, right = _build(node.left, symbols), _build(node.right, symbols)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if isinstance(right, sympy.Integer) and abs(int(right)) > _MAX_EXPONENT:
                raise ValidationError(f"exponent above {_MAX_EXPONENT} is refused")
            return left**right
    raise ValidationError("the formula uses syntax outside COLUMN = EXPRESSION with integers and columns")


def _parse_formula(formula: str, columns: Sequence[str]) -> tuple[str, Any]:
    """Read ``COLUMN = EXPRESSION`` and return the column and the sympy expression of the right side."""
    parts = formula.split("=")
    if len(parts) != 2:
        raise ValidationError("a formula has the form COLUMN = EXPRESSION")
    target, right = parts[0].strip(), parts[1].strip()
    if target not in columns:
        raise ValidationError(f"{target!r} is not a column of the table")
    symbols = {name: sympy.Symbol(name) for name in columns if name != target}
    try:
        tree = ast.parse(right, mode="eval")
    except SyntaxError as exc:
        raise ValidationError(f"the expression {right!r} is not valid") from exc
    return target, _build(tree.body, symbols)


def _failing_row(expression: Any, target: str, table: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    for row in table:
        values = {sympy.Symbol(name): value for name, value in row.items() if name != target}
        if expression.subs(values) != sympy.Integer(row[target]):
            return dict(row)
    return None


def _ranges(table: Sequence[Mapping[str, Any]], target: str) -> dict[str, tuple[int, int]]:
    ranges: dict[str, tuple[int, int]] = {}
    for name in table[0]:
        if name == target:
            continue
        values = [int(row[name]) for row in table]
        ranges[name] = (min(values), max(values))
    return ranges


def _record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments, "result": result}


def propose_conjectures(
    table: Sequence[Mapping[str, Any]],
    client: SupportsComplete | None = None,
    count: int = 3,
) -> list[Conjecture]:
    """Propose conjectures for a table of integer rows and check each one against every row.

    Parameters
    ----------
    table
        Rows of integers with the same columns, for example ``{"k": 1, "n": 3, "count": 7}``.
    client
        The chat client; ``None`` uses the configured client.
    count
        The largest number of proposals to keep.

    Returns
    -------
    list of Conjecture
        One conjecture per accepted proposal, with status ``open`` when the formula holds on every row and
        ``refuted`` with the failing row as the counterexample otherwise. A proposal whose formula cannot be
        read, or whose column is unknown, is dropped.

    Raises
    ------
    ValidationError
        If the table is empty, its rows differ in their columns or hold non-integers, or ``count`` is below 1.
    """
    if count < 1:
        raise ValidationError("count must be at least 1")
    columns = _check_table(table)
    rows = [dict(row) for row in table]
    rows_text = "\n".join(" ".join(f"{name}={row[name]}" for name in columns) for row in rows)
    evidence = [_record("table", {"rows": len(rows)}, rows)]
    reply = run_copilot(
        _FEATURE,
        PROPOSAL_PROMPT.name,
        {"count": str(count), "columns": ", ".join(columns), "rows": rows_text},
        client=client,
        evidence=evidence,
        schema=PROPOSAL_SCHEMA,
    )
    proposals = (reply.data or {}).get("proposals", [])
    conjectures: list[Conjecture] = []
    for proposal in proposals:
        if len(conjectures) == count:
            break
        try:
            target, expression = _parse_formula(str(proposal["predicted_formula"]), columns)
        except ValidationError:
            continue
        statement = str(proposal["statement"]).strip() or str(proposal["predicted_formula"]).strip()
        failing = _failing_row(expression, target, rows)
        identifier = f"P{len(conjectures) + 1:03d}"
        if failing is None:
            status = "open"
            record: dict[str, Any] = {
                "description": f"formula checked on {len(rows)} rows; no row failed",
                "outcome": "consistent",
                "record_id": None,
                "recorded": _now(),
            }
        else:
            status = "refuted"
            record = {
                "description": "counterexample: the formula fails on this row",
                "outcome": "counterexample",
                "record_id": None,
                "counterexample": failing,
                "recorded": _now(),
            }
        conjectures.append(
            Conjecture(
                id=identifier,
                statement=statement,
                parameters=_ranges(rows, target),
                evidence=[record],
                status=status,
                created=_now(),
            )
        )
    return conjectures
