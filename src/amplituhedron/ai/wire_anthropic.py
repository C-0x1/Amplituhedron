"""The Anthropic Messages wire format.

:func:`build_anthropic_request` produces the JSON body of ``POST {base}/v1/messages``,
:func:`anthropic_headers` the authentication headers, and :func:`parse_anthropic_response` reads the
answer. The Messages API wants the system prompt outside the message list, strictly alternating user and
assistant turns, and tool results as content blocks of a user turn; the encoder takes care of all three.

Examples
--------
>>> from amplituhedron.ai.messages import system, user
>>> path, payload = build_anthropic_request("some-model", [system("Be brief."), user("Hello")], max_tokens=64)
>>> path
'/v1/messages'
>>> payload["system"], payload["messages"]
('Be brief.', [{'role': 'user', 'content': 'Hello'}])
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolCall, ToolSpec, Usage
from amplituhedron.core.errors import ValidationError

__all__ = [
    "ANTHROPIC_PATH",
    "DEFAULT_ANTHROPIC_VERSION",
    "anthropic_headers",
    "build_anthropic_request",
    "encode_anthropic_messages",
    "parse_anthropic_response",
]

ANTHROPIC_PATH = "/v1/messages"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


def anthropic_headers(api_key: str, version: str | None = None) -> dict[str, str]:
    """The headers of a Messages request.

    The API version is ``version`` if given, else the environment variable ``ANTHROPIC_VERSION``, else
    ``2023-06-01``.
    """
    chosen = version or os.environ.get("ANTHROPIC_VERSION", "").strip() or DEFAULT_ANTHROPIC_VERSION
    return {"x-api-key": api_key, "anthropic-version": chosen, "content-type": "application/json"}


def _blocks(message: Message) -> tuple[str, list[dict[str, Any]]]:
    """The wire role and content blocks of one neutral message."""
    if message.role == "tool":
        block = {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
        return "user", [block]
    blocks: list[dict[str, Any]] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
    return message.role, blocks


def _is_plain(blocks: list[dict[str, Any]]) -> bool:
    return len(blocks) == 1 and blocks[0]["type"] == "text"


def encode_anthropic_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Encode the non-system messages as alternating user and assistant turns.

    Adjacent messages with the same wire role are merged into one turn, so consecutive tool results (and a
    user message that follows them) share a single user turn with the ``tool_result`` blocks first. A turn
    that is plain text is sent as a string; empty text is dropped because the API rejects empty blocks.

    Raises
    ------
    ValidationError
        If the first turn does not come from the user.
    """
    turns: list[tuple[str, list[dict[str, Any]]]] = []
    for message in messages:
        if message.role == "system":
            continue
        role, blocks = _blocks(message)
        if not blocks:
            continue
        if turns and turns[-1][0] == role:
            turns[-1][1].extend(blocks)
        else:
            turns.append((role, blocks))
    if turns and turns[0][0] != "user":
        raise ValidationError("the first message after the system prompt must come from the user")
    encoded: list[dict[str, Any]] = []
    for role, blocks in turns:
        ordered = sorted(blocks, key=lambda block: block["type"] != "tool_result")
        encoded.append({"role": role, "content": ordered[0]["text"] if _is_plain(ordered) else ordered})
    return encoded


def build_anthropic_request(
    model: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec] | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
    stream: bool = False,
) -> tuple[str, dict[str, Any]]:
    """The path and JSON body of a Messages request.

    System messages are joined into ``system``; ``temperature`` is left out when it is ``None``.
    """
    turns = encode_anthropic_messages(messages)
    if not turns:
        raise ValidationError("a request needs at least one non-empty message that is not a system message")
    payload: dict[str, Any] = {"model": model, "max_tokens": int(max_tokens), "messages": turns}
    instructions = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    if instructions:
        payload["system"] = instructions
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
            for tool in tools
        ]
    if stream:
        payload["stream"] = True
    return ANTHROPIC_PATH, payload


def parse_anthropic_response(data: Mapping[str, Any]) -> ChatResponse:
    """Convert a Messages answer into a :class:`ChatResponse`.

    The text is the concatenation of the ``text`` blocks and the tool calls come from the ``tool_use``
    blocks; thinking blocks are ignored.

    Raises
    ------
    ProviderError
        If the payload is an error object or a ``tool_use`` block has an input that is not an object.
    """
    if data.get("type") == "error":
        error = data.get("error") or {}
        detail = error.get("message") if isinstance(error, dict) else str(error)
        raise ProviderError(None, str(detail or "the provider reported an error"), provider="anthropic")
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in data.get("content") or ():
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        elif block.get("type") == "tool_use":
            arguments = block.get("input")
            name = str(block.get("name", ""))
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise ProviderError(
                    None,
                    f"the model sent an input for the tool {name!r} that is not an object",
                    provider="anthropic",
                )
            calls.append(ToolCall(str(block.get("id") or f"toolu_{len(calls) + 1}"), name, arguments))
    usage = data.get("usage") or {}
    return ChatResponse(
        text="".join(texts),
        tool_calls=tuple(calls),
        usage=Usage(int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)),
        model=str(data.get("model", "")),
        provider="anthropic",
        stop_reason=data.get("stop_reason"),
        continuation=None,
        raw=dict(data),
    )
