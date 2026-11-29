r"""Structured output: ask a model for JSON, validate it against a schema and repair invalid replies.

Three layers are provided. :func:`validate_json` checks data against a small subset of JSON Schema
(``type``, ``properties``, ``required``, ``items``, ``enum``, ``minimum``, ``maximum``; every other keyword
is ignored). :func:`extract_json` finds the first JSON object in a reply, also inside a code fence or after
some introductory words. :func:`complete_json` asks a client for JSON only, validates the reply and, when it
is invalid, sends the validation errors back to the model for a limited number of repairs.

Examples
--------
>>> schema = {"type": "object", "properties": {"k": {"type": "integer", "minimum": 0}}, "required": ["k"]}
>>> validate_json({"k": 2}, schema)
[]
>>> validate_json({"k": -1}, schema)
['$.k: -1 is less than the minimum 0']
>>> extract_json('Here it is:\n```json\n{"k": 2}\n```')
{'k': 2}
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.messages import Message, Usage
from amplituhedron.core.errors import ValidationError

__all__ = ["JsonReply", "complete_json", "extract_json", "request_json", "validate_json"]

__features__ = ("AI13",)

_INSTRUCTION = (
    "Reply with one JSON object and nothing else: no explanation and no code fence. "
    "The object must conform to this JSON Schema:\n{schema}"
)
_REPAIR = (
    "Your reply was not accepted:\n{errors}\nReply again with one corrected JSON object and nothing else."
)
_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


@dataclass(frozen=True)
class JsonReply:
    """A validated JSON answer with the bookkeeping of the exchange that produced it.

    Parameters
    ----------
    data
        The validated object.
    text
        The model reply the object was read from.
    attempts
        The number of requests that were needed (1 when the first reply was valid).
    usage
        Token counts summed over all attempts.
    model, provider
        As reported by the last response.
    """

    data: dict[str, Any] = field(hash=False)
    text: str
    attempts: int
    usage: Usage
    model: str = ""
    provider: str = ""


def validate_json(data: Any, schema: Mapping[str, Any]) -> list[str]:
    """Check ``data`` against a schema and return one message per violation (an empty list means valid).

    Supported keywords: ``type`` (a name or a list of names), ``properties``, ``required``, ``items``,
    ``enum``, ``minimum`` and ``maximum``. Each message starts with the path of the offending value, with
    ``$`` for the root. Booleans are not accepted as numbers.

    Raises
    ------
    ValidationError
        If the schema itself is malformed, for example when it names an unknown type.

    Examples
    --------
    >>> validate_json([1, "x"], {"type": "array", "items": {"type": "integer"}})
    ['$[1]: expected integer, got string']
    """
    _check_schema(schema, "$")
    errors: list[str] = []
    _validate(data, schema, "$", errors)
    return errors


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object found in ``text``.

    The object may be the whole text, sit inside a code fence or follow other words. Braces inside
    strings are handled correctly because every candidate is read with a real JSON parser.

    Raises
    ------
    ValidationError
        If the text contains no JSON object.

    Examples
    --------
    >>> extract_json('The cell is {"window": [2, 5, 4, 7], "note": "a } brace"} as requested.')
    {'window': [2, 5, 4, 7], 'note': 'a } brace'}
    """
    if not isinstance(text, str):
        raise ValidationError("the reply to read JSON from must be a string")
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    raise ValidationError("the reply does not contain a JSON object")


def request_json(
    client: SupportsComplete,
    messages: Sequence[Message] | str,
    schema: Mapping[str, Any],
    repairs: int = 2,
) -> JsonReply:
    """Ask for a JSON object that satisfies ``schema`` and return it with usage and attempt counts.

    The request for JSON and the schema are appended to the last user message. An invalid reply is
    answered with its validation errors, at most ``repairs`` times.

    Parameters
    ----------
    client
        Anything with a ``complete`` method.
    messages
        The conversation, or one prompt string.
    schema
        The schema the object must satisfy (see :func:`validate_json` for the supported keywords).
    repairs
        How many times an invalid reply may be sent back for correction.

    Raises
    ------
    ValidationError
        If the last allowed reply is still invalid; the message lists its errors.
    """
    if isinstance(repairs, bool) or not isinstance(repairs, int) or repairs < 0:
        raise ValidationError(f"repairs must be a non-negative integer, got {repairs!r}")
    _check_schema(schema, "$")
    conversation = _with_instruction(messages, schema)
    usage = Usage()
    errors: list[str] = []
    for attempt in range(1, repairs + 2):
        response = client.complete(conversation)
        usage = usage + response.usage
        try:
            data = extract_json(response.text)
            errors = validate_json(data, schema)
        except ValidationError as exc:
            errors = [str(exc)]
        if not errors:
            return JsonReply(data, response.text, attempt, usage, response.model, response.provider)
        conversation.append(Message("assistant", response.text))
        listing = "\n".join(f"- {error}" for error in errors)
        conversation.append(Message("user", _REPAIR.format(errors=listing)))
    raise ValidationError(
        f"no valid JSON after {repairs + 1} attempt(s); the last reply had these errors: " + "; ".join(errors)
    )


def complete_json(
    client: SupportsComplete,
    messages: Sequence[Message] | str,
    schema: Mapping[str, Any],
    repairs: int = 2,
) -> dict[str, Any]:
    """Ask for a JSON object that satisfies ``schema`` and return the object.

    This is :func:`request_json` without the bookkeeping.

    Raises
    ------
    ValidationError
        If the reply is still invalid after the last repair.

    Examples
    --------
    >>> from amplituhedron.ai.mock import mock_client
    >>> schema = {"type": "object", "properties": {"k": {"type": "integer"}}, "required": ["k"]}
    >>> complete_json(mock_client(['{"k": "two"}', '{"k": 2}']), "Give k.", schema)
    {'k': 2}
    """
    return request_json(client, messages, schema, repairs).data


def _with_instruction(messages: Sequence[Message] | str, schema: Mapping[str, Any]) -> list[Message]:
    """Copy the conversation and add the request for JSON to its last user message."""
    instruction = _INSTRUCTION.format(schema=json.dumps(schema, indent=1, sort_keys=True))
    if isinstance(messages, str):
        return [Message("user", f"{messages}\n\n{instruction}")]
    conversation = list(messages)
    if not conversation or not all(isinstance(message, Message) for message in conversation):
        raise ValidationError(
            "messages must be a non-empty sequence of Message objects, or one prompt string"
        )
    last = conversation[-1]
    if last.role == "user":
        conversation[-1] = Message("user", f"{last.content}\n\n{instruction}")
    else:
        conversation.append(Message("user", instruction))
    return conversation


def _type_name(value: Any) -> str:
    """The JSON Schema name of the type of a Python value."""
    for name in ("null", "boolean", "integer", "number", "string", "array", "object"):
        if _TYPE_CHECKS[name](value):
            return name
    return type(value).__name__


def _check_schema(schema: Any, path: str) -> None:
    """Raise :class:`ValidationError` unless the schema uses the supported keywords correctly."""
    if not isinstance(schema, Mapping):
        raise ValidationError(f"the schema at {path} must be a JSON object")
    if "type" in schema:
        names = _type_names(schema["type"])
        if not names or any(name not in _TYPE_CHECKS for name in names):
            raise ValidationError(f"unknown type {schema['type']!r} in the schema at {path}")
    if not isinstance(schema.get("enum", []), list | tuple):
        raise ValidationError(f"enum at {path} must be a list")
    required = schema.get("required", [])
    if not isinstance(required, list | tuple) or not all(isinstance(key, str) for key in required):
        raise ValidationError(f"required at {path} must be a list of keys")
    for keyword in ("minimum", "maximum"):
        if keyword in schema and not _TYPE_CHECKS["number"](schema[keyword]):
            raise ValidationError(f"{keyword} at {path} must be a number")
    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ValidationError(f"properties at {path} must be a JSON object")
    for key, subschema in properties.items():
        _check_schema(subschema, f"{path}.{key}")
    if "items" in schema:
        _check_schema(schema["items"], f"{path}[]")


def _type_names(declared: Any) -> list[str]:
    if isinstance(declared, str):
        return [declared]
    return list(declared) if isinstance(declared, list | tuple) else []


def _validate(data: Any, schema: Mapping[str, Any], path: str, errors: list[str]) -> None:
    """Append the violations of a well-formed schema to ``errors``."""
    if "type" in schema:
        names = _type_names(schema["type"])
        if not any(_TYPE_CHECKS[name](data) for name in names):
            errors.append(f"{path}: expected {' or '.join(names)}, got {_type_name(data)}")
            return
    if "enum" in schema and not any(_same(data, option) for option in schema["enum"]):
        errors.append(f"{path}: {data!r} is not one of {list(schema['enum'])!r}")
    if _TYPE_CHECKS["number"](data):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: {data!r} is less than the minimum {schema['minimum']!r}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: {data!r} is greater than the maximum {schema['maximum']!r}")
    if isinstance(data, dict):
        for key in schema.get("required", ()):
            if key not in data:
                errors.append(f"{path}: the required key {key!r} is missing")
        for key, subschema in schema.get("properties", {}).items():
            if key in data:
                _validate(data[key], subschema, f"{path}.{key}", errors)
    if isinstance(data, list) and "items" in schema:
        for index, item in enumerate(data):
            _validate(item, schema["items"], f"{path}[{index}]", errors)


def _same(value: Any, option: Any) -> bool:
    """Equality that keeps booleans apart from the numbers 0 and 1."""
    return isinstance(value, bool) == isinstance(option, bool) and bool(value == option)
