"""The OpenAI Responses wire format.

:func:`build_responses_request` produces the JSON body of ``POST {base}/responses`` and
:func:`parse_responses_response` reads the answer. The Responses API keeps conversation state on the
server: every answer carries an id, and a follow-up request that names it as ``previous_response_id``
only has to send what is new (typically the results of the tool calls the model just made).

Examples
--------
>>> from amplituhedron.ai.messages import system, user
>>> path, payload = build_responses_request("some-model", [system("Be brief."), user("Hello")], max_tokens=64)
>>> path
'/responses'
>>> payload["instructions"], payload["input"]
('Be brief.', [{'role': 'user', 'content': 'Hello'}])
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolCall, ToolSpec, Usage
from amplituhedron.ai.wire_openai_chat import decode_tool_arguments
from amplituhedron.core.errors import ValidationError

__all__ = ["RESPONSES_PATH", "build_responses_request", "encode_responses_input", "parse_responses_response"]

RESPONSES_PATH = "/responses"


def encode_responses_input(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Encode the non-system messages as Responses input items.

    Text turns become ``{"role", "content"}`` items, the tool calls of an assistant turn become
    ``function_call`` items, and tool results become ``function_call_output`` items.
    """
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.role == "tool":
            items.append(
                {"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content}
            )
            continue
        if message.content or not message.tool_calls:
            items.append({"role": message.role, "content": message.content})
        for call in message.tool_calls:
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                }
            )
    return items


def _after_last_assistant(messages: Sequence[Message]) -> Sequence[Message]:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "assistant":
            return messages[index + 1 :]
    return messages


def build_responses_request(
    model: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec] | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
    continuation: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """The path and JSON body of a Responses request.

    System messages are joined into ``instructions``. When ``continuation`` holds a
    ``previous_response_id`` the server already knows the conversation up to the last assistant turn, so
    only the messages after it are sent. ``temperature`` is left out when it is ``None``.
    """
    previous = (continuation or {}).get("previous_response_id")
    items = encode_responses_input(_after_last_assistant(messages) if previous else messages)
    if not items:
        raise ValidationError("a request needs at least one message that is not a system message")
    payload: dict[str, Any] = {"model": model, "input": items, "max_output_tokens": int(max_tokens)}
    instructions = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    if instructions:
        payload["instructions"] = instructions
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "strict": False,
            }
            for tool in tools
        ]
    if previous:
        payload["previous_response_id"] = previous
    return RESPONSES_PATH, payload


def _stop_reason(data: Mapping[str, Any], has_calls: bool) -> str:
    if data.get("status") == "incomplete":
        reason = (data.get("incomplete_details") or {}).get("reason")
        return "length" if reason in (None, "max_output_tokens") else str(reason)
    return "tool_calls" if has_calls else "stop"


def parse_responses_response(data: Mapping[str, Any], provider: str = "openai") -> ChatResponse:
    """Convert a Responses answer into a :class:`ChatResponse`.

    The text is the concatenation of the ``output_text`` parts of every ``message`` item; ``function_call``
    items become tool calls; reasoning items are ignored. The ``continuation`` of the result names the
    response id, and an ``incomplete`` answer has the stop reason ``"length"``.

    Raises
    ------
    ProviderError
        If the answer reports a failure, or a tool call carries arguments that are not a JSON object.
    """
    if data.get("status") == "failed" or data.get("error"):
        error = data.get("error") or {}
        detail = error.get("message") if isinstance(error, dict) else str(error)
        raise ProviderError(None, f"the response failed: {detail or 'no reason given'}", provider=provider)
    texts: list[str] = []
    refusals: list[str] = []
    calls: list[ToolCall] = []
    for item in data.get("output") or ():
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for part in item.get("content") or ():
                if isinstance(part, dict) and part.get("type") == "output_text":
                    texts.append(str(part.get("text", "")))
                elif isinstance(part, dict) and part.get("type") == "refusal":
                    refusals.append(str(part.get("refusal", "")))
        elif item.get("type") == "function_call":
            name = str(item.get("name", ""))
            identifier = str(item.get("call_id") or item.get("id") or f"call_{len(calls) + 1}")
            calls.append(
                ToolCall(identifier, name, decode_tool_arguments(item.get("arguments"), provider, name))
            )
    usage = data.get("usage") or {}
    response_id = data.get("id")
    return ChatResponse(
        text="".join(texts) or "".join(refusals),
        tool_calls=tuple(calls),
        usage=Usage(int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)),
        model=str(data.get("model", "")),
        provider=provider,
        stop_reason=_stop_reason(data, bool(calls)),
        continuation={"previous_response_id": response_id} if response_id else None,
        raw=dict(data),
    )
