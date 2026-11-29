"""Streaming answers: a server-sent-events parser, and text streaming for the chat and Anthropic wires.

:func:`parse_sse` turns the lines of an ``text/event-stream`` answer into JSON objects, following the
event format: ``data:`` lines of one event are joined with newlines, a blank line ends an event, comments
start with a colon, and the OpenAI-style ``[DONE]`` marker ends the stream.

:func:`stream_text` sends a streaming request, calls ``on_delta`` with each piece of text as it arrives, and
returns one :class:`~amplituhedron.ai.messages.ChatResponse` whose text is the concatenation of the pieces.
Tool calls are assembled from their streamed fragments as well. The Responses wire is not streamed here, so
its answer is delivered to ``on_delta`` in one piece. The mock provider delivers its reply in three chunks.

Examples
--------
>>> events = list(parse_sse(['data: {"n": 1}', "", 'data: {"n": 2}', "", "data: [DONE]"]))
>>> [event["n"] for event in events]
[1, 2]
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolCall, ToolSpec, Usage
from amplituhedron.ai.wire_anthropic import build_anthropic_request
from amplituhedron.ai.wire_openai_chat import build_chat_request, decode_tool_arguments
from amplituhedron.core.errors import ValidationError

__all__ = ["MOCK_CHUNKS", "parse_sse", "stream_text"]

__features__ = ("AI05",)

MOCK_CHUNKS = 3

_DONE = "[DONE]"


def _event_from(data_lines: Sequence[str]) -> dict[str, Any] | None:
    """The decoded event, or ``None`` for the end-of-stream marker."""
    payload = "\n".join(data_lines)
    if payload.strip() == _DONE:
        return None
    try:
        value = json.loads(payload)
    except ValueError:
        raise ProviderError(None, "a stream event is not valid JSON", retryable=False) from None
    if not isinstance(value, dict):
        raise ProviderError(None, "a stream event is not a JSON object", retryable=False)
    return value


def parse_sse(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield the JSON object of every event in a server-sent-events stream.

    Events without ``data:`` lines are skipped. The stream stops at the ``[DONE]`` marker, and lines after it
    are not read.

    Raises
    ------
    ProviderError
        If an event's data is not valid JSON or not a JSON object.
    """
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line == "":
            if data:
                event = _event_from(data)
                data = []
                if event is None:
                    return
                yield event
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if name == "data":
            text = value[1:] if value.startswith(" ") else value
            if text.strip() == _DONE:
                return
            data.append(text)
    if data:
        event = _event_from(data)
        if event is not None:
            yield event


def _split(text: str, parts: int) -> list[str]:
    """Cut ``text`` into ``parts`` pieces of nearly equal length, without empty pieces."""
    bounds = [round(len(text) * index / parts) for index in range(parts + 1)]
    return [text[start:end] for start, end in zip(bounds, bounds[1:], strict=False) if end > start]


def _error_text(event: dict[str, Any]) -> str | None:
    if event.get("type") == "error" or "error" in event:
        error = event.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("type") or "the stream reported an error")
        return str(error or "the stream reported an error")
    return None


def _openai_stream(client: Any, lines: Iterable[str], on_delta: Callable[[str], Any] | None) -> ChatResponse:
    parts: list[str] = []
    slots: dict[int, dict[str, str]] = {}
    usage = Usage(0, 0)
    model, stop_reason = str(client.config.model or ""), None
    for event in parse_sse(lines):
        message = _error_text(event)
        if message is not None:
            raise ProviderError(None, message, provider=client.provider)
        model = str(event.get("model") or model)
        if isinstance(event.get("usage"), dict):
            usage = Usage(
                int(event["usage"].get("prompt_tokens") or 0),
                int(event["usage"].get("completion_tokens") or 0),
            )
        for choice in event.get("choices") or ():
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
                if on_delta is not None:
                    on_delta(content)
            for fragment in delta.get("tool_calls") or ():
                slot = slots.setdefault(
                    int(fragment.get("index", 0)), {"id": "", "name": "", "arguments": ""}
                )
                slot["id"] = fragment.get("id") or slot["id"]
                function = fragment.get("function") or {}
                slot["name"] += str(function.get("name") or "")
                slot["arguments"] += str(function.get("arguments") or "")
            stop_reason = choice.get("finish_reason") or stop_reason
    calls = _tool_calls(slots, client.provider)
    return ChatResponse(
        "".join(parts),
        calls,
        usage,
        model,
        client.provider,
        stop_reason or ("tool_calls" if calls else "stop"),
    )


def _tool_calls(slots: dict[int, dict[str, str]], provider: str) -> tuple[ToolCall, ...]:
    calls = []
    for index in sorted(slots):
        slot = slots[index]
        identifier = slot["id"] or f"call_{index + 1}"
        calls.append(
            ToolCall(
                identifier, slot["name"], decode_tool_arguments(slot["arguments"], provider, slot["name"])
            )
        )
    return tuple(calls)


def _anthropic_stream(
    client: Any, lines: Iterable[str], on_delta: Callable[[str], Any] | None
) -> ChatResponse:
    parts: list[str] = []
    slots: dict[int, dict[str, str]] = {}
    input_tokens = output_tokens = 0
    model, stop_reason = str(client.config.model or ""), None
    for event in parse_sse(lines):
        message = _error_text(event)
        if message is not None:
            raise ProviderError(None, message, provider="anthropic")
        kind = event.get("type")
        if kind == "message_start":
            started = event.get("message") or {}
            model = str(started.get("model") or model)
            input_tokens = int((started.get("usage") or {}).get("input_tokens") or 0)
        elif kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use":
                slots[int(event.get("index", 0))] = {
                    "id": str(block.get("id", "")),
                    "name": str(block.get("name", "")),
                    "arguments": "",
                }
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                parts.append(str(delta["text"]))
                if on_delta is not None:
                    on_delta(str(delta["text"]))
            elif delta.get("type") == "input_json_delta":
                slot = slots.setdefault(int(event.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                slot["arguments"] += str(delta.get("partial_json") or "")
        elif kind == "message_delta":
            stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
            output_tokens = int((event.get("usage") or {}).get("output_tokens") or output_tokens)
    calls = _tool_calls(slots, "anthropic")
    return ChatResponse(
        "".join(parts),
        calls,
        Usage(input_tokens, output_tokens),
        model,
        "anthropic",
        stop_reason or ("tool_use" if calls else "end_turn"),
    )


def stream_text(
    client: Any,
    messages: Sequence[Message] | str,
    on_delta: Callable[[str], Any] | None = None,
    tools: Sequence[ToolSpec] | None = None,
) -> ChatResponse:
    """Send a conversation as a streaming request and return the complete answer.

    ``on_delta`` is called with each non-empty piece of text, in order, so the concatenation of the pieces is
    the text of the returned response. Usage is taken from the stream when the provider reports it.

    Raises
    ------
    ProviderError
        If the key is missing, the stream reports an error, or an event is malformed.
    ValidationError
        If no message is given.
    """
    conversation = [Message("user", messages)] if isinstance(messages, str) else list(messages)
    if not conversation:
        raise ValidationError("a streaming request needs at least one message")
    wire = str(client.wire)
    if wire == "mock":
        response = client.complete(conversation, tools)
        if on_delta is not None:
            for piece in _split(response.text, MOCK_CHUNKS):
                on_delta(piece)
        return response
    if wire == "responses":
        response = client.complete(conversation, tools)
        if on_delta is not None and response.text:
            on_delta(response.text)
        return response
    headers = client.auth_headers()
    model = client.resolved_model()
    config = client.config
    if wire == "anthropic":
        path, payload = build_anthropic_request(
            model, conversation, tools, config.max_tokens, config.temperature, stream=True
        )
        lines = client.transport.post_stream(config.base_url + path, headers, payload, config.timeout)
        return _anthropic_stream(client, lines, on_delta)
    path, payload = build_chat_request(
        model, conversation, tools, config.max_tokens, config.temperature, client.token_param, stream=True
    )
    lines = client.transport.post_stream(config.base_url + path, headers, payload, config.timeout)
    return _openai_stream(client, lines, on_delta)
