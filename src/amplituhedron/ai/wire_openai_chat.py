"""The Chat Completions wire format, used by OpenAI, xAI and every OpenAI-compatible server.

:func:`build_chat_request` turns neutral messages into the JSON body of ``POST {base}/chat/completions``
and :func:`parse_chat_response` turns the answer back into a
:class:`~amplituhedron.ai.messages.ChatResponse`.

Examples
--------
>>> from amplituhedron.ai.messages import user
>>> path, payload = build_chat_request("some-model", [user("Hello")], max_tokens=64)
>>> path
'/chat/completions'
>>> payload
{'model': 'some-model', 'messages': [{'role': 'user', 'content': 'Hello'}], 'max_completion_tokens': 64}
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolCall, ToolSpec, Usage
from amplituhedron.core.errors import ValidationError

__all__ = [
    "CHAT_PATH",
    "TOKEN_PARAMS",
    "build_chat_request",
    "decode_tool_arguments",
    "encode_chat_messages",
    "parse_chat_response",
]

CHAT_PATH = "/chat/completions"
TOKEN_PARAMS = ("max_completion_tokens", "max_tokens")


def encode_chat_messages(messages: Iterable[Message]) -> list[dict[str, Any]]:
    """Encode neutral messages as Chat Completions message objects."""
    encoded: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            encoded.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
        elif message.tool_calls:
            encoded.append(
                {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                        }
                        for call in message.tool_calls
                    ],
                }
            )
        else:
            encoded.append({"role": message.role, "content": message.content})
    return encoded


def build_chat_request(
    model: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec] | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
    token_param: str = "max_completion_tokens",
    stream: bool = False,
) -> tuple[str, dict[str, Any]]:
    """The path and JSON body of a Chat Completions request.

    ``token_param`` is the name of the output limit: ``max_completion_tokens`` for current OpenAI and xAI
    models, ``max_tokens`` for older compatible servers. ``temperature`` is left out when it is ``None``.
    """
    if token_param not in TOKEN_PARAMS:
        raise ValidationError(f"token_param must be one of {TOKEN_PARAMS}, got {token_param!r}")
    if not messages:
        raise ValidationError("a request needs at least one message")
    payload: dict[str, Any] = {
        "model": model,
        "messages": encode_chat_messages(messages),
        token_param: int(max_tokens),
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
    if stream:
        payload["stream"] = True
    return CHAT_PATH, payload


def _text(content: Any) -> str:
    """Message content as text; some servers send a list of typed parts instead of a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        return "".join(part for part in parts if isinstance(part, str))
    return ""


def decode_tool_arguments(raw: Any, provider: str, name: str) -> dict[str, Any]:
    """Decode the arguments of a tool call, which OpenAI-style providers send as a JSON string.

    Raises
    ------
    ProviderError
        If the string is not valid JSON or does not decode to a JSON object.

    Examples
    --------
    >>> decode_tool_arguments('{"k": 2, "n": 4}', "openai", "count_cells")
    {'k': 2, 'n': 4}
    >>> decode_tool_arguments("", "openai", "list_topics")
    {}
    """
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    try:
        arguments = json.loads(raw)
    except (TypeError, ValueError):
        raise ProviderError(
            None, f"the model sent arguments for the tool {name!r} that are not valid JSON", provider=provider
        ) from None
    if not isinstance(arguments, dict):
        raise ProviderError(
            None,
            f"the model sent arguments for the tool {name!r} that are not a JSON object",
            provider=provider,
        )
    return arguments


def parse_chat_response(data: Mapping[str, Any], provider: str = "openai") -> ChatResponse:
    """Convert a Chat Completions answer into a :class:`ChatResponse`.

    Raises
    ------
    ProviderError
        If the answer has no choices, or a tool call carries arguments that are not a JSON object.
    """
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProviderError(None, "the answer contains no choices", provider=provider)
    choice = choices[0]
    message = choice.get("message") or {}
    text = _text(message.get("content"))
    if not text and isinstance(message.get("refusal"), str):
        text = message["refusal"]
    calls: list[ToolCall] = []
    for index, call in enumerate(message.get("tool_calls") or ()):
        function = call.get("function") or {}
        name = str(function.get("name", ""))
        identifier = str(call.get("id") or f"call_{index + 1}")
        calls.append(
            ToolCall(identifier, name, decode_tool_arguments(function.get("arguments"), provider, name))
        )
    usage = data.get("usage") or {}
    return ChatResponse(
        text=text,
        tool_calls=tuple(calls),
        usage=Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)),
        model=str(data.get("model", "")),
        provider=provider,
        stop_reason=choice.get("finish_reason"),
        continuation=None,
        raw=dict(data),
    )
