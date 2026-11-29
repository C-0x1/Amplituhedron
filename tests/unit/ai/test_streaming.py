"""Streaming: SSE parsing, OpenAI and Anthropic streams, tool-call fragments, errors, chunked mock replies."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.config import load_ai_config
from amplituhedron.ai.messages import ChatResponse, ProviderError, ToolCall, ToolSpec, Usage, user
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.streaming import MOCK_CHUNKS, parse_sse, stream_text
from amplituhedron.ai.transport import FakeTransport
from amplituhedron.core.errors import ValidationError

OPENAI_KEY = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
ANTHROPIC_KEY = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"
TOOL = ToolSpec("count_cells", "Count cells.", {"type": "object", "properties": {"k": {"type": "integer"}}})


def sse(event):
    """One server-sent data line for a JSON-serialisable event."""
    return "data: " + json.dumps(event)


def chunk(text=None, finish=None, **extra):
    """An OpenAI-style streamed chunk."""
    delta = {} if text is None else {"content": text}
    body = {"model": "gpt-test", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    body.update(extra)
    return sse(body)


def block_event(kind, **fields):
    """An Anthropic streamed event whose type is ``kind``."""
    return sse({"type": kind, **fields})


def tool_fragment(index, call_id=None, name=None, arguments=None, finish=None):
    """An OpenAI-style streamed chunk carrying one fragment of a tool call."""
    function = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    fragment = {"index": index, "function": function}
    if call_id is not None:
        fragment["id"] = call_id
    choice = {"index": 0, "delta": {"tool_calls": [fragment]}, "finish_reason": finish}
    return sse({"choices": [choice]})


OPENAI_STREAM = [
    chunk("There "),
    "",
    chunk("are 33 "),
    "",
    chunk("cells.", finish="stop", usage={"prompt_tokens": 20, "completion_tokens": 6}),
    "",
    "data: [DONE]",
    "",
]

ANTHROPIC_STREAM = [
    "event: message_start",
    block_event(
        "message_start", message={"model": "claude-test", "usage": {"input_tokens": 25, "output_tokens": 1}}
    ),
    "",
    block_event("content_block_start", index=0, content_block={"type": "text", "text": ""}),
    "",
    block_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "There are "}),
    "",
    block_event("content_block_delta", index=0, delta={"type": "text_delta", "text": "33 cells."}),
    "",
    block_event("content_block_stop", index=0),
    "",
    block_event("message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 8}),
    "",
    block_event("message_stop"),
    "",
]


def openai_client(monkeypatch, stream_lines, extra=None):
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    transport = FakeTransport([("/chat/completions", stream_lines)] + (extra or []))
    return ChatClient(load_ai_config(provider="openai", model="gpt-test"), transport), transport


def anthropic_client(monkeypatch, stream_lines):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    transport = FakeTransport([("/v1/messages", stream_lines)])
    return ChatClient(load_ai_config(provider="anthropic", model="claude-test"), transport), transport


def test_parse_sse_yields_events_and_stops_at_done():
    events = list(
        parse_sse(
            ['data: {"n": 1}', "", ": a comment", 'data: {"n": 2}', "", "data: [DONE]", 'data: {"n": 3}', ""]
        )
    )
    assert events == [{"n": 1}, {"n": 2}]


def test_parse_sse_joins_multi_line_data_and_accepts_a_final_event_without_blank_line():
    lines = ['data: {"a":', "data: 1}", "", 'data: {"b": 2}']
    assert list(parse_sse(lines)) == [{"a": 1}, {"b": 2}]


def test_parse_sse_skips_events_without_data_and_tolerates_crlf():
    lines = ["event: ping", "", 'data: {"ok": true}\r', "\r"]
    assert list(parse_sse(lines)) == [{"ok": True}]


def test_parse_sse_rejects_malformed_events():
    with pytest.raises(ProviderError, match="not valid JSON"):
        list(parse_sse(["data: {broken", ""]))
    with pytest.raises(ProviderError, match="not a JSON object"):
        list(parse_sse(["data: [1, 2]", ""]))


def test_openai_stream_text_and_usage(monkeypatch):
    client, transport = openai_client(monkeypatch, OPENAI_STREAM)
    chunks = []
    response = stream_text(client, [user("How many cells?")], on_delta=chunks.append)
    assert response.text == "There are 33 cells."
    assert "".join(chunks) == response.text
    assert chunks == ["There ", "are 33 ", "cells."]
    assert response.usage == Usage(20, 6)
    assert (response.provider, response.model, response.stop_reason) == ("openai", "gpt-test", "stop")
    assert transport.requests[0]["payload"]["stream"] is True


def test_anthropic_stream_text_and_usage(monkeypatch):
    client, transport = anthropic_client(monkeypatch, ANTHROPIC_STREAM)
    chunks = []
    response = stream_text(client, "How many cells?", chunks.append)
    assert response.text == "There are 33 cells."
    assert chunks == ["There are ", "33 cells."]
    assert response.usage == Usage(25, 8)
    assert (response.provider, response.model, response.stop_reason) == (
        "anthropic",
        "claude-test",
        "end_turn",
    )
    assert transport.requests[0]["payload"]["stream"] is True
    assert transport.requests[0]["url"] == "https://api.anthropic.com/v1/messages"


def test_openai_tool_call_fragments_are_assembled(monkeypatch):
    lines = [
        tool_fragment(0, call_id="call_9", name="count_cells", arguments='{"k": '),
        "",
        tool_fragment(0, arguments="2}", finish="tool_calls"),
        "",
        "data: [DONE]",
    ]
    client, _ = openai_client(monkeypatch, lines)
    response = stream_text(client, "count", tools=[TOOL])
    assert response.text == ""
    assert response.tool_calls == (ToolCall("call_9", "count_cells", {"k": 2}),)
    assert response.stop_reason == "tool_calls"


def test_openai_tool_call_without_id_gets_a_generated_one(monkeypatch):
    lines = [
        tool_fragment(1, name="f", arguments=""),
        "",
        "data: [DONE]",
    ]
    client, _ = openai_client(monkeypatch, lines)
    response = stream_text(client, "x")
    assert response.tool_calls == (ToolCall("call_2", "f", {}),)
    assert response.stop_reason == "tool_calls"


def test_anthropic_tool_use_blocks_are_assembled(monkeypatch):
    lines = [
        block_event("message_start", message={"model": "claude-test", "usage": {"input_tokens": 5}}),
        "",
        block_event(
            "content_block_start",
            index=1,
            content_block={"type": "tool_use", "id": "toolu_7", "name": "count_cells"},
        ),
        "",
        block_event(
            "content_block_delta", index=1, delta={"type": "input_json_delta", "partial_json": '{"k": 2, '}
        ),
        "",
        block_event(
            "content_block_delta", index=1, delta={"type": "input_json_delta", "partial_json": '"n": 4}'}
        ),
        "",
        block_event("message_delta", delta={"stop_reason": "tool_use"}, usage={"output_tokens": 12}),
        "",
    ]
    client, _ = anthropic_client(monkeypatch, lines)
    response = stream_text(client, "count", tools=[TOOL])
    assert response.tool_calls == (ToolCall("toolu_7", "count_cells", {"k": 2, "n": 4}),)
    assert response.stop_reason == "tool_use"
    assert response.usage == Usage(5, 12)


def test_anthropic_tool_use_without_arguments_and_unknown_events_are_ignored(monkeypatch):
    lines = [
        block_event(
            "content_block_start", index=0, content_block={"type": "tool_use", "id": "toolu_1", "name": "f"}
        ),
        "",
        block_event("ping"),
        "",
        block_event("content_block_delta", index=0, delta={"type": "thinking_delta", "thinking": "hm"}),
        "",
    ]
    client, _ = anthropic_client(monkeypatch, lines)
    response = stream_text(client, "count")
    assert response.tool_calls == (ToolCall("toolu_1", "f", {}),)
    assert response.text == ""
    assert response.stop_reason == "tool_use"


def test_error_events_inside_a_stream_raise_provider_errors(monkeypatch):
    openai_lines = ['data: {"error": {"message": "server overloaded"}}', ""]
    client, _ = openai_client(monkeypatch, openai_lines)
    with pytest.raises(ProviderError, match="server overloaded") as caught:
        stream_text(client, "x")
    assert caught.value.provider == "openai"
    anthropic_lines = [
        'data: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}',
        "",
    ]
    client, _ = anthropic_client(monkeypatch, anthropic_lines)
    with pytest.raises(ProviderError, match="Overloaded"):
        stream_text(client, "x")


def test_bare_error_values_inside_a_stream_are_reported(monkeypatch):
    client, _ = openai_client(monkeypatch, ['data: {"error": "plain reason"}', ""])
    with pytest.raises(ProviderError, match="plain reason"):
        stream_text(client, "x")
    client, _ = openai_client(monkeypatch, ['data: {"error": null}', ""])
    with pytest.raises(ProviderError, match="the stream reported an error"):
        stream_text(client, "x")
    client, _ = anthropic_client(monkeypatch, ['data: {"type": "error", "error": {}}', ""])
    with pytest.raises(ProviderError, match="the stream reported an error"):
        stream_text(client, "x")


def test_mock_reply_is_delivered_in_three_chunks_that_concatenate_to_the_text():
    client = mock_client(script=["abcdefghijklmnopqrstuvwxyz0123456789"])
    chunks = []
    response = stream_text(client, "hello", chunks.append)
    assert MOCK_CHUNKS == 3
    assert len(chunks) == 3
    assert "".join(chunks) == response.text == "abcdefghijklmnopqrstuvwxyz0123456789"
    assert all(chunks)


def test_mock_empty_reply_produces_no_chunks():
    chunks = []
    response = stream_text(mock_client(script=[""]), "hello", chunks.append)
    assert response.text == "" and chunks == []


def test_streaming_without_a_callback_still_returns_the_answer(monkeypatch):
    client, _ = openai_client(monkeypatch, OPENAI_STREAM)
    assert stream_text(client, "question").text == "There are 33 cells."


def test_responses_wire_delivers_the_whole_answer_as_one_chunk(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    answer = {
        "id": "resp_1",
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "whole"}]}],
    }
    transport = FakeTransport([("/responses", answer)])
    client = ChatClient(load_ai_config(model="gpt-test", wire="responses"), transport)
    chunks = []
    assert stream_text(client, "q", chunks.append).text == "whole"
    assert chunks == ["whole"]
    silent = FakeTransport([("/responses", {"status": "completed", "output": []})])
    quiet = ChatClient(load_ai_config(model="gpt-test", wire="responses"), silent)
    assert stream_text(quiet, "q", chunks.append).text == ""
    assert chunks == ["whole"]


def test_missing_key_is_reported_before_any_request(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    transport = FakeTransport([])
    client = ChatClient(load_ai_config(provider="openai", model="gpt-test"), transport)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        stream_text(client, "x")
    assert transport.requests == []


def test_a_streaming_request_needs_a_message():
    with pytest.raises(ValidationError, match="at least one message"):
        stream_text(mock_client(), [])


def test_a_conversation_object_is_accepted_and_the_chat_callback_is_optional(monkeypatch):
    client, transport = openai_client(monkeypatch, OPENAI_STREAM)
    response = stream_text(client, [user("first"), user("second")], tools=[TOOL])
    assert response.text == "There are 33 cells."
    assert len(transport.requests[0]["payload"]["messages"]) == 2
    assert "tools" in transport.requests[0]["payload"]


def test_chat_response_type_of_a_stream_result(monkeypatch):
    client, _ = openai_client(monkeypatch, OPENAI_STREAM)
    assert isinstance(stream_text(client, "x"), ChatResponse)
