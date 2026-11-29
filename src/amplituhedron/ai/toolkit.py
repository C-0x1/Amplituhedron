"""A registry of laboratory functions that a language model may call, with validated arguments.

A function becomes a tool when it is decorated with :func:`tool`. Its JSON Schema comes from the type hints
(``int``, ``float``, ``str``, ``bool``, ``list[...]``, unions and ``Literal[...]``) and from the parameter
descriptions of the numpy-style docstring. :func:`call_tool` validates a request against that schema, runs the
function and returns a plain dictionary; it never raises.

Matrices travel as lists of rows of integers or ``"p/q"`` strings. Results are converted with
:func:`~amplituhedron.core.serialization.to_jsonable` and carry the epistemic status of the answer.

Examples
--------
>>> exact_scalar("3/7")
Fraction(3, 7)
>>> fraction_text(exact_scalar("26/36"))
'13/18'
>>> exact_matrix([[1, "1/2"], [0, 1]])
[[Fraction(1, 1), Fraction(1, 2)], [Fraction(0, 1), Fraction(1, 1)]]
"""

from __future__ import annotations

import copy
import importlib
import inspect
import re
import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Literal

from amplituhedron._autoload import iter_module_files
from amplituhedron.ai.messages import ToolSpec
from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.serialization import to_jsonable
from amplituhedron.core.status import Result, Status
from amplituhedron.core.types import ExactMatrix, to_exact, to_fraction

__all__ = [
    "MatrixInput",
    "RegisteredTool",
    "ScalarInput",
    "call_tool",
    "exact_matrix",
    "exact_scalar",
    "export_anthropic",
    "export_mcp",
    "export_openai",
    "fraction_text",
    "registered_tools",
    "tool",
    "tool_specs",
    "unregister_tool",
]

__features__ = ("AI11",)

ScalarInput = int | str
"""A rational number as a tool argument: an integer or a string ``"p/q"``."""

MatrixInput = list[list[int | str]]
"""A matrix as a tool argument: rows of :data:`ScalarInput` values."""

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SCALAR_TYPES: dict[Any, str] = {int: "integer", float: "number", str: "string", bool: "boolean"}
_SECTIONS = frozenset({"Returns", "Raises", "Examples", "Notes", "See Also", "Yields", "Warns"})
_REGISTRY: dict[str, RegisteredTool] = {}


@dataclass(frozen=True)
class RegisteredTool:
    """A function registered as a tool: its name, description, function, JSON Schema, status and module."""

    name: str
    description: str
    function: Callable[..., Any]
    parameters: dict[str, Any]
    status: Status
    module: str

    def spec(self) -> ToolSpec:
        """The tool as a :class:`~amplituhedron.ai.messages.ToolSpec`."""
        return ToolSpec(self.name, self.description, copy.deepcopy(self.parameters))


def tool(
    name: str | Callable[..., Any] | None = None,
    description: str | None = None,
    status: str | Status = Status.EXACT,
) -> Callable[..., Any]:
    """Register the decorated function as a tool and return it unchanged.

    Parameters
    ----------
    name
        Name used by the model; defaults to the function name.
    description
        Text shown to the model; defaults to the docstring summary.
    status
        Status of plain return values; a ``Result`` carries its own.

    Returns
    -------
    callable
        A decorator, which also works bare as ``@tool``.
    """
    if callable(name):
        return _register(name, None, None, Status.EXACT)

    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        return _register(function, name, description, status)

    return decorate


def registered_tools() -> dict[str, RegisteredTool]:
    """All registered tools by name, after importing every module of :mod:`amplituhedron.ai.tools`."""
    _load_tool_modules()
    return {key: _REGISTRY[key] for key in sorted(_REGISTRY)}


def unregister_tool(name: str) -> None:
    """Remove a tool from the registry; unknown names are ignored."""
    _REGISTRY.pop(name, None)


def tool_specs(names: Iterable[str] | None = None) -> list[ToolSpec]:
    """Specifications of the named tools in the order given, or of every tool sorted by name."""
    available = registered_tools()
    if names is None:
        return [entry.spec() for entry in available.values()]
    chosen = []
    for key in names:
        if key not in available:
            raise ValidationError(f"unknown tool {key!r}")
        chosen.append(available[key].spec())
    return chosen


def call_tool(name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate the arguments, run the named tool and describe the outcome. This function never raises.

    Returns
    -------
    dict
        On success ``{"ok": True, "result": ..., "status": ..., "tool": name}``; on failure
        ``{"ok": False, "error": <exception type>, "message": <text>, "tool": name}``.

    Examples
    --------
    >>> call_tool("no_such_tool")["error"]
    'ValidationError'
    """
    try:
        available = registered_tools()
        if name not in available:
            raise ValidationError(f"unknown tool {name!r}")
        entry = available[name]
        outcome = entry.function(**_validated_arguments(entry, arguments))
        value, status = (
            (outcome.value, outcome.status) if isinstance(outcome, Result) else (outcome, entry.status)
        )
        return {"ok": True, "result": to_jsonable(value), "status": status.value, "tool": name}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "message": str(exc), "tool": name}


def export_openai(specs: Iterable[ToolSpec]) -> list[dict[str, Any]]:
    """Tool definitions for the Chat Completions ``tools`` field: ``type`` and ``function`` keys."""
    return [
        {
            "type": "function",
            "function": {
                "name": s.name,
                "description": s.description,
                "parameters": copy.deepcopy(s.parameters),
            },
        }
        for s in specs
    ]


def export_anthropic(specs: Iterable[ToolSpec]) -> list[dict[str, Any]]:
    """Tool definitions for the Messages API ``tools`` field: ``name``, ``description``, ``input_schema``."""
    return [
        {"name": s.name, "description": s.description, "input_schema": copy.deepcopy(s.parameters)}
        for s in specs
    ]


def export_mcp(specs: Iterable[ToolSpec]) -> list[dict[str, Any]]:
    """Tool definitions for MCP ``tools/list``: ``name``, ``description`` and ``inputSchema``."""
    return [
        {"name": s.name, "description": s.description, "inputSchema": copy.deepcopy(s.parameters)}
        for s in specs
    ]


def exact_scalar(value: ScalarInput) -> Fraction:
    """Convert an integer or a ``"p/q"`` string to an exact fraction.

    Examples
    --------
    >>> exact_scalar(-4)
    Fraction(-4, 1)
    >>> exact_scalar("-2/6")
    Fraction(-1, 3)
    """
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValidationError(f"expected an integer or a 'p/q' string, got {value!r}")
    return to_fraction(value)


def exact_matrix(rows: MatrixInput) -> ExactMatrix:
    """Convert rows of integers or ``"p/q"`` strings to an exact matrix; empty or ragged input is rejected."""
    try:
        return to_exact(rows)
    except DimensionError as exc:
        raise ValidationError(str(exc)) from exc


def fraction_text(value: Fraction | ScalarInput) -> str:
    """Render an exact value as text: ``"13/18000"``, or ``"3"`` for an integer.

    Examples
    --------
    >>> fraction_text(Fraction(6, 4))
    '3/2'
    """
    return str(to_fraction(value))


def _register(
    function: Callable[..., Any], name: str | None, description: str | None, status: str | Status
) -> Callable[..., Any]:
    """Build the schema of ``function`` and store it in the registry."""
    key = function.__name__ if name is None else name
    if not _NAME.fullmatch(key):
        raise ValidationError(f"a tool name must be 1 to 64 letters, digits, '_' or '-', got {key!r}")
    existing = _REGISTRY.get(key)
    if existing is not None and (existing.module, existing.function.__qualname__) != (
        function.__module__,
        function.__qualname__,
    ):
        raise ValidationError(f"tool {key!r} is already registered by {existing.module}")
    summary = " ".join(description.split()) if description is not None else _summary(function.__doc__)
    if not summary:
        raise ValidationError(f"tool {key!r} needs a description or a docstring")
    schema = _schema_of(function)
    _REGISTRY[key] = RegisteredTool(key, summary, function, schema, Status(status), function.__module__)
    return function


def _schema_of(function: Callable[..., Any]) -> dict[str, Any]:
    """The JSON Schema object for the arguments of ``function``."""
    hints = typing.get_type_hints(function)
    docs = _parameter_docs(function.__doc__)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param in inspect.signature(function).parameters.values():
        where = f"parameter {param.name!r} of {function.__name__!r}"
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ValidationError(f"tool {function.__name__!r} may not take *args or **kwargs")
        if param.name not in hints:
            raise ValidationError(f"{where} needs a type hint")
        if param.name not in docs:
            raise ValidationError(f"{where} needs a description")
        properties[param.name] = {**_schema_for_type(hints[param.name]), "description": docs[param.name]}
        if param.default is param.empty:
            required.append(param.name)
    schema: dict[str, Any] = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


def _schema_for_type(annotation: Any) -> dict[str, Any]:
    """Translate one supported type hint to a JSON Schema fragment."""
    if annotation is NoneType:
        return {"type": "null"}
    if annotation in _SCALAR_TYPES:
        return {"type": _SCALAR_TYPES[annotation]}
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is list and len(args) == 1:
        return {"type": "array", "items": _schema_for_type(args[0])}
    if origin is Literal:
        return {"enum": list(args)}
    if origin is UnionType or origin is typing.Union:
        return {"anyOf": [_schema_for_type(arg) for arg in args]}
    raise ValidationError(f"unsupported type hint {annotation!r} for a tool argument")


def _validated_arguments(entry: RegisteredTool, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
    """Check a request against the schema and return the keyword arguments to pass."""
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        raise ValidationError("tool arguments must be a JSON object")
    properties = entry.parameters["properties"]
    unexpected = sorted(set(arguments) - set(properties))
    if unexpected:
        raise ValidationError(f"unexpected argument(s) for {entry.name!r}: {', '.join(unexpected)}")
    missing = [key for key in entry.parameters.get("required", ()) if key not in arguments]
    if missing:
        raise ValidationError(f"missing required argument(s) for {entry.name!r}: {', '.join(missing)}")
    for key, value in arguments.items():
        _check_value(value, properties[key], f"argument {key!r}")
    return dict(arguments)


def _check_value(value: Any, schema: Mapping[str, Any], where: str) -> None:
    """Raise :class:`ValidationError` unless ``value`` satisfies the schema fragment."""
    if "anyOf" in schema:
        if not any(_passes(value, branch, where) for branch in schema["anyOf"]):
            raise ValidationError(f"{where} does not match any of the allowed forms")
        return
    if "enum" in schema and value not in schema["enum"]:
        raise ValidationError(f"{where} must be one of {schema['enum']!r}, got {value!r}")
    kind = schema.get("type")
    if kind is None:
        return
    if not _IS_KIND[kind](value):
        raise ValidationError(f"{where} must be of type {kind}, got {type(value).__name__}")
    if kind == "array":
        for index, item in enumerate(value):
            _check_value(item, schema["items"], f"{where}[{index}]")


def _passes(value: Any, schema: Mapping[str, Any], where: str) -> bool:
    """Whether ``value`` satisfies ``schema`` without raising."""
    try:
        _check_value(value, schema, where)
    except ValidationError:
        return False
    return True


_IS_KIND: dict[str, Callable[[Any], bool]] = {
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "array": lambda v: isinstance(v, list | tuple),
}


def _summary(doc: str | None) -> str:
    """The first paragraph of a docstring, on one line."""
    paragraphs = inspect.cleandoc(doc or "").split("\n\n")
    return " ".join(paragraphs[0].split())


def _parameter_docs(doc: str | None) -> dict[str, str]:
    """Map each parameter named in the numpy-style ``Parameters`` section to its description."""
    lines = inspect.cleandoc(doc or "").splitlines()
    starts = [i for i in range(len(lines) - 1) if lines[i] == "Parameters" and set(lines[i + 1]) == {"-"}]
    if not starts:
        return {}
    parts: dict[str, list[str]] = {}
    current: list[str] = []
    for line in lines[starts[0] + 2 :]:
        if line.strip() and not line[0].isspace():
            if line in _SECTIONS:
                break
            names = [part.strip() for part in line.split(":", 1)[0].split(",")]
            current = [name for name in names if name.isidentifier()]
            for name in current:
                parts.setdefault(name, [])
        elif line.strip():
            for name in current:
                parts[name].append(line.strip())
    return {name: " ".join(words) for name, words in parts.items() if words}


def _load_tool_modules() -> None:
    """Import every public module of :mod:`amplituhedron.ai.tools` so that its tools register themselves."""
    package = importlib.import_module("amplituhedron.ai.tools")
    for root in package.__path__:
        for path in iter_module_files(Path(root)):
            importlib.import_module(f"{package.__name__}.{path.stem}")
