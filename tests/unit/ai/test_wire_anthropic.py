"""Anthropic Messages wire: golden payload, role alternation, headers and response parsing."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.messages import (
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    assistant,
    system,
    tool_result,
    user,
)
from amplituhedron.ai.wire_anthropic import (
    ANTHROPIC_PATH,
    DEFAULT_ANTHROPIC_VERSION,
    anthropic_headers,
    build_anthropic_request,
    encode_anthropic_messages,
    parse_anthropic_response,
)
from amplituhedron.core.errors import ValidationError

SCHEMA = {
    "type": "object",
    "properties": {"k": {"type": "integer"}, "n": {"type": "integer"}},
    "required": ["k", "n"],
}
TOOL = ToolSpec("count_cells", "Count the positroid cells of Gr+(k,n).", SCHEMA)
FIRST = ToolCall("toolu_01", "count_cells", {"k": 2, "n": 4})
SECOND = ToolCall("toolu_02", "count_cells", {"k": 1, "n": 3})
SECRET = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"


def test_golden_payload_with_tool_call_two_results_and_a_user_turn():
    conversation = [
        system("You are a careful assistant."),
        user("Compare Gr+(2,4) and Gr+(1,3)."),
        assistant("I will count both.", [FIRST, SECOND]),
        tool_result("toolu_01", '{"result": 33}'),
        tool_result("toolu_02", '{"result": 7}'),
        user("Also say which is larger."),
    ]
    path, payload = build_anthropic_request("claude-test", conversation, tools=[TOOL], max_tokens=512)
    assert path == ANTHROPIC_PATH == "/v1/messages"
    assert payload == {
        "model": "claude-test",
        "max_tokens": 512,
        "messages": [
            {"role": "user", "content": "Compare Gr+(2,4) and Gr+(1,3)."},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will count both."},
                    {"type": "tool_use", "id": "toolu_01", "name": "count_cells", "input": {"k": 2, "n": 4}},
                    {"type": "tool_use", "id": "toolu_02", "name": "count_cells", "input": {"k": 1, "n": 3}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": '{"result": 33}'},
                    {"type": "tool_result", "tool_use_id": "toolu_02", "content": '{"result": 7}'},
                    {"type": "text", "text": "Also say which is larger."},
                ],
            },
        ],
        "system": "You are a careful assistant.",
        "tools": [
            {
                "name": "count_cells",
                "description": "Count the positroid cells of Gr+(k,n).",
                "input_schema": SCHEMA,
            }
        ],
    }
    json.dumps(payload)


def test_assistant_turn_without_text_has_only_tool_use_blocks():
    encoded = encode_anthropic_messages([user("count"), assistant("", [FIRST])])
    assert encoded[1] == {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_01", "name": "count_cells", "input": {"k": 2, "n": 4}}],
    }


def _roles(conversation):
    return [turn["role"] for turn in encode_anthropic_messages(conversation)]


def test_role_alternation_is_enforced_by_merging_adjacent_turns():
    conversation = [
        user("one"),
        user("two"),
        assistant("a"),
        assistant("b", [FIRST]),
        tool_result("toolu_01", "33"),
        user("three"),
        system("ignored here"),
        user("four"),
        assistant(""),
        assistant("done"),
    ]
    assert _roles(conversation) == ["user", "assistant", "user", "assistant"]
    encoded = encode_anthropic_messages(conversation)
    assert encoded[0]["content"] == [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    assert [block["type"] for block in encoded[1]["content"]] == ["text", "text", "tool_use"]
    assert [block["type"] for block in encoded[2]["content"]] == ["tool_result", "text", "text"]
    assert encoded[3] == {"role": "assistant", "content": "done"}
    for first, second in zip(encoded, encoded[1:], strict=False):
        assert first["role"] != second["role"]


def test_tool_results_are_placed_before_text_in_a_merged_user_turn():
    encoded = encode_anthropic_messages(
        [user("q"), assistant("", [FIRST]), user("extra"), tool_result("toolu_01", "33")]
    )
    assert [block["type"] for block in encoded[2]["content"]] == ["tool_result", "text"]


def test_conversation_must_start_with_the_user_and_must_not_be_empty():
    with pytest.raises(ValidationError, match="from the user"):
        build_anthropic_request("m", [assistant("hello"), user("hi")])
    with pytest.raises(ValidationError, match="at least one"):
        build_anthropic_request("m", [system("only a system prompt")])
    with pytest.raises(ValidationError, match="at least one"):
        build_anthropic_request("m", [user("")])


def test_optional_fields():
    minimal = build_anthropic_request("m", [user("hello")])[1]
    assert minimal == {"model": "m", "max_tokens": 4096, "messages": [{"role": "user", "content": "hello"}]}
    full = build_anthropic_request(
        "m", [system("A."), system("B."), user("hello")], temperature=0.0, stream=True
    )[1]
    assert full["system"] == "A.\n\nB."
    assert full["temperature"] == 0.0
    assert full["stream"] is True


def test_headers_contain_the_three_keys_and_a_default_version(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_VERSION", raising=False)
    headers = anthropic_headers(SECRET)
    assert headers == {
        "x-api-key": SECRET,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    assert DEFAULT_ANTHROPIC_VERSION == "2023-06-01"


def test_version_can_be_overridden_by_argument_or_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_VERSION", "2099-01-01")
    assert anthropic_headers(SECRET)["anthropic-version"] == "2099-01-01"
    assert anthropic_headers(SECRET, "2024-10-22")["anthropic-version"] == "2024-10-22"
    monkeypatch.setenv("ANTHROPIC_VERSION", "  ")
    assert anthropic_headers(SECRET)["anthropic-version"] == "2023-06-01"


CANNED = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-test-2026",
    "content": [
        {"type": "thinking", "thinking": "The user wants a count.", "signature": "sig"},
        {"type": "text", "text": "I will count "},
        {"type": "text", "text": "the cells."},
        {"type": "tool_use", "id": "toolu_01", "name": "count_cells", "input": {"k": 2, "n": 4}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 120, "output_tokens": 45},
}


def test_parse_canned_response_with_text_and_tool_use_blocks():
    response = parse_anthropic_response(CANNED)
    assert response.text == "I will count the cells."
    assert response.tool_calls == (FIRST,)
    assert response.usage == Usage(120, 45)
    assert response.model == "claude-test-2026"
    assert response.provider == "anthropic"
    assert response.stop_reason == "tool_use"
    assert response.continuation is None
    assert response.raw == CANNED


def test_parse_tolerates_missing_fields_and_reports_truncation():
    empty = parse_anthropic_response({})
    assert (empty.text, empty.tool_calls, empty.usage, empty.stop_reason) == ("", (), Usage(0, 0), None)
    truncated = parse_anthropic_response({"content": ["junk"], "stop_reason": "max_tokens"})
    assert truncated.truncated
    no_input = parse_anthropic_response({"content": [{"type": "tool_use", "name": "f"}]})
    assert no_input.tool_calls == (ToolCall("toolu_1", "f", {}),)


def test_error_payloads_and_bad_tool_input_raise_provider_error():
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    with pytest.raises(ProviderError, match="Overloaded") as caught:
        parse_anthropic_response(error)
    assert caught.value.provider == "anthropic"
    with pytest.raises(ProviderError, match="reported an error"):
        parse_anthropic_response({"type": "error"})
    with pytest.raises(ProviderError, match="not an object"):
        parse_anthropic_response({"content": [{"type": "tool_use", "id": "t", "name": "f", "input": [1, 2]}]})


def test_headers_never_appear_in_the_repr_of_errors():
    headers = anthropic_headers(SECRET)
    with pytest.raises(ProviderError) as caught:
        parse_anthropic_response({"type": "error", "error": {"message": "invalid x-api-key"}})
    for rendering in (repr(caught.value), str(caught.value), repr(caught.value.args)):
        assert headers["x-api-key"] not in rendering
