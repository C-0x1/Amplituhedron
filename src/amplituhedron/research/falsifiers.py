"""Falsifiers: small arithmetic claims over integers, read by a restricted walker and never run with ``eval``.

A falsifier is a Python-style expression such as ``cells(1, n) == 2 ** n``. Only the names listed in
:data:`FUNCTION_NAMES`, integer and boolean constants, arithmetic, comparisons, ``and``/``or``/``not`` and
the function calls are accepted. Anything else (attributes, subscripts, comprehensions, imports, keyword
arguments, ``is``) is refused before evaluation, so a notebook file can be shared without running code.

Examples
--------
>>> evaluate_falsifier("cells(1, n) == 2 ** n", {"n": 1})
False
>>> evaluate_falsifier("cells(1, n) == 2 ** n - 1", {"n": 3})
True
>>> check_falsifier("cells(1, n) == 2 ** n", ["n"])
>>> check_falsifier("__import__('os')", ["n"])
Traceback (most recent call last):
    ...
amplituhedron.core.errors.ValidationError: falsifier may only call cells, min, max and abs
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Collection, Mapping
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.enumeration import count_cells

__all__ = ["FUNCTION_NAMES", "check_falsifier", "evaluate_falsifier"]
__features__ = ()

_MAX_CELLS_N = 10
_MAX_EXPONENT = 64


def _cells(k: int, n: int) -> int:
    if not (1 <= k <= n <= _MAX_CELLS_N):
        raise ValidationError(f"cells({k}, {n}) is outside 1 <= k <= n <= {_MAX_CELLS_N}")
    return count_cells(k, n)


_FUNCTIONS: dict[str, Callable[..., Any]] = {"cells": _cells, "min": min, "max": max, "abs": abs}
FUNCTION_NAMES: frozenset[str] = frozenset(_FUNCTIONS)
_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
}
_CMPOPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_PLAIN_NODES = (
    ast.Expression,
    ast.Name,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Load,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
)


def _parse(text: str) -> ast.Expression:
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValidationError(f"falsifier is not a valid expression: {text!r}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int | float | bool):
                raise ValidationError("falsifier constants must be numbers or booleans")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise ValidationError("falsifier uses an unsupported arithmetic operator")
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARYOPS:
                raise ValidationError("falsifier uses an unsupported unary operator")
        elif isinstance(node, ast.Compare):
            if any(type(op) not in _CMPOPS for op in node.ops):
                raise ValidationError("falsifier uses an unsupported comparison")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS or node.keywords:
                raise ValidationError("falsifier may only call cells, min, max and abs")
        elif not isinstance(node, _PLAIN_NODES):
            raise ValidationError(f"falsifier uses unsupported syntax: {type(node).__name__}")
    return tree


def _variables(tree: ast.Expression) -> set[str]:
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in called}


def _eval(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValidationError(f"falsifier name {node.id!r} has no value")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        return _UNARYOPS[type(node.op)](_eval(node.operand, env))
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValidationError(f"exponent above {_MAX_EXPONENT} is refused")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.BoolOp):
        is_and = isinstance(node.op, ast.And)
        for value in node.values:
            truth = bool(_eval(value, env))
            if is_and and not truth:
                return False
            if not is_and and truth:
                return True
        return is_and
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _eval(comparator, env)
            if not _CMPOPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return _FUNCTIONS[node.func.id](*(_eval(arg, env) for arg in node.args))
    raise ValidationError(f"cannot evaluate {type(node).__name__}")


def check_falsifier(text: str, names: Collection[str]) -> None:
    """Check that a falsifier uses only supported syntax and names that have values.

    Parameters
    ----------
    text:
        The falsifier expression.
    names:
        The parameter names that will be supplied when it is evaluated.

    Raises
    ------
    ValidationError
        If the syntax is unsupported or the expression uses a name not in ``names``.
    """
    unknown = _variables(_parse(text)) - set(names)
    if unknown:
        raise ValidationError(f"falsifier uses names without ranges: {sorted(unknown)}")


def evaluate_falsifier(text: str, env: Mapping[str, int]) -> bool:
    """Evaluate a falsifier at one integer point without ``eval``.

    Parameters
    ----------
    text:
        The arithmetic claim, for example ``"cells(1, n) == 2 ** n"``.
    env:
        Values for every free name in ``text``.

    Returns
    -------
    bool
        ``True`` when the claim holds at this point.

    Raises
    ------
    ValidationError
        If the text is not in the supported syntax or a name has no value.
    """
    tree = _parse(text)
    missing = _variables(tree) - set(env)
    if missing:
        raise ValidationError(f"falsifier needs values for {sorted(missing)}")
    return bool(_eval(tree, env))
