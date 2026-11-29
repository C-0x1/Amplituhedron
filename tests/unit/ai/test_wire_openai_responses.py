"""Responses wire: golden request payloads, continuation trimming and response parsing."""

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
from amplituhedron.ai.wire_openai_responses import (
    RESPONSES_PATH,
    build_responses_request,
    encode_responses_input,
    parse_responses_response,
)
from amplituhedron.core.errors import ValidationError

SCHEMA = {
    "type": "object",
    "properties": {"k": {"type": "integer"}, "n": {"type": "integer"}},
    "required": ["k", "n"],
}
TOOL = ToolSpec("count_cells", "Count the positroid cells of Gr+(k,n).", SCHEMA)
CONVERSATION = [system("You are a careful assistant."), user("How many cells does Gr+(2,4) have?")]
CALL = ToolCall("call_abc", "count_cells", {"k": 2, "n": 4})


def test_golden_request_for_system_user_and_one_tool():
    path, payload = build_responses_request("gpt-test", CONVERSATION, tools=[TOOL], max_tokens=512)
    assert path == RESPONSES_PATH == "/responses"
    assert payload == {
        "model": "gpt-test",
        "input": [{"role": "user", "content": "How many cells does Gr+(2,4) have?"}],
        "max_output_tokens": 512,
        "instructions": "You are a careful assistant.",
        "tools": [
            {
                "type": "function",
                "name": "count_cells",
                "description": "Count the positroid cells of Gr+(k,n).",
                "parameters": SCHEMA,
                "strict": False,
            }
        ],
    }
    json.dumps(payload)


def test_temperature_is_omitted_when_none_and_sent_otherwise():
    assert "temperature" not in build_responses_request("m", CONVERSATION)[1]
    assert build_responses_request("m", CONVERSATION, temperature=0.2)[1]["temperature"] == 0.2


def test_optional_fields_are_absent_by_default_and_system_messages_are_joined():
    payload = build_responses_request("m", [user("hello")])[1]
    assert payload == {
        "model": "m",
        "input": [{"role": "user", "content": "hello"}],
        "max_output_tokens": 4096,
    }
    joined = build_responses_request("m", [system("First."), user("hello"), system("Second.")])[1]
    assert joined["instructions"] == "First.\n\nSecond."


def test_full_history_encodes_tool_calls_and_results_as_items():
    history = [*CONVERSATION, assistant("Let me count.", [CALL]), tool_result("call_abc", '{"result": 33}')]
    assert encode_responses_input(history) == [
        {"role": "user", "content": "How many cells does Gr+(2,4) have?"},
        {"role": "assistant", "content": "Let me count."},
        {
            "type": "function_call",
            "call_id": "call_abc",
            "name": "count_cells",
            "arguments": '{"k": 2, "n": 4}',
        },
        {"type": "function_call_output", "call_id": "call_abc", "output": '{"result": 33}'},
    ]
    silent = encode_responses_input([user("q"), assistant("", [CALL])])
    assert [item.get("type", item.get("role")) for item in silent] == ["user", "function_call"]


def test_continuation_trims_the_input_to_the_trailing_tool_results():
    second = ToolCall("call_def", "count_cells", {"k": 1, "n": 3})
    history = [
        *CONVERSATION,
        assistant("", [CALL, second]),
        tool_result("call_abc", '{"result": 33}'),
        tool_result("call_def", '{"result": 7}'),
    ]
    _, payload = build_responses_request(
        "gpt-test", history, tools=[TOOL], continuation={"previous_response_id": "resp_1"}
    )
    assert payload["previous_response_id"] == "resp_1"
    assert payload["input"] == [
        {"type": "function_call_output", "call_id": "call_abc", "output": '{"result": 33}'},
        {"type": "function_call_output", "call_id": "call_def", "output": '{"result": 7}'},
    ]
    assert payload["instructions"] == "You are a careful assistant."
    assert payload["tools"][0]["name"] == "count_cells"
    _, full = build_responses_request("gpt-test", history, continuation={"other": 1})
    assert "previous_response_id" not in full
    assert len(full["input"]) == 5


def test_continuation_also_carries_a_new_user_turn():
    history = [user("first"), assistant("answer"), user("follow-up")]
    _, payload = build_responses_request("m", history, continuation={"previous_response_id": "resp_7"})
    assert payload["input"] == [{"role": "user", "content": "follow-up"}]


def test_continuation_without_an_assistant_turn_sends_everything():
    _, payload = build_responses_request(
        "m", [user("only turn")], continuation={"previous_response_id": "resp_3"}
    )
    assert payload["input"] == [{"role": "user", "content": "only turn"}]
    assert payload["previous_response_id"] == "resp_3"


def test_requests_without_input_are_rejected():
    with pytest.raises(ValidationError, match="at least one message"):
        build_responses_request("m", [system("only instructions")])
    with pytest.raises(ValidationError, match="at least one message"):
        build_responses_request(
            "m", [user("q"), assistant("a")], continuation={"previous_response_id": "resp_1"}
        )


CANNED = {
    "id": "resp_abc123",
    "object": "response",
    "status": "completed",
    "model": "gpt-test-2026",
    "output": [
        {"id": "rs_1", "type": "reasoning", "summary": []},
        {
            "id": "fc_1",
            "type": "function_call",
            "status": "completed",
            "call_id": "call_abc",
            "name": "count_cells",
            "arguments": '{"k": 2, "n": 4}',
        },
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": "I will count ", "annotations": []},
                {"type": "output_text", "text": "the cells.", "annotations": []},
            ],
        },
    ],
    "usage": {"input_tokens": 90, "output_tokens": 40, "total_tokens": 130},
}


def test_parse_canned_payload_with_reasoning_function_call_and_message():
    response = parse_responses_response(CANNED, "openai")
    assert response.text == "I will count the cells."
    assert response.tool_calls == (ToolCall("call_abc", "count_cells", {"k": 2, "n": 4}),)
    assert response.usage == Usage(90, 40)
    assert response.model == "gpt-test-2026"
    assert response.provider == "openai"
    assert response.stop_reason == "tool_calls"
    assert response.continuation == {"previous_response_id": "resp_abc123"}
    assert response.raw == CANNED


def test_stop_reasons():
    text_only = {
        "id": "r",
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}],
    }
    assert parse_responses_response(text_only).stop_reason == "stop"
    incomplete = {
        "id": "r",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [],
    }
    parsed = parse_responses_response(incomplete)
    assert parsed.stop_reason == "length" and parsed.truncated and parsed.text == ""
    assert parse_responses_response({"id": "r", "status": "incomplete", "output": []}).stop_reason == "length"
    filtered = {
        "id": "r",
        "status": "incomplete",
        "incomplete_details": {"reason": "content_filter"},
        "output": [],
    }
    assert parse_responses_response(filtered).stop_reason == "content_filter"


def test_parse_tolerates_missing_fields_and_reads_refusals():
    assert parse_responses_response({}).continuation is None
    assert parse_responses_response({}).usage == Usage(0, 0)
    refusal = {
        "id": "r",
        "output": ["junk", {"type": "message", "content": [{"type": "refusal", "refusal": "No."}, "junk"]}],
    }
    assert parse_responses_response(refusal).text == "No."
    no_call_id = {
        "id": "r",
        "output": [{"type": "function_call", "id": "fc_9", "name": "f", "arguments": "{}"}],
    }
    assert parse_responses_response(no_call_id).tool_calls == (ToolCall("fc_9", "f", {}),)


def test_malformed_tool_arguments_raise_provider_error():
    broken = json.loads(json.dumps(CANNED))
    broken["output"][1]["arguments"] = "{not json"
    with pytest.raises(ProviderError, match="count_cells"):
        parse_responses_response(broken, "openai")


def test_failed_responses_raise_provider_error():
    failed = {
        "id": "r",
        "status": "failed",
        "error": {"code": "server_error", "message": "The model failed."},
    }
    with pytest.raises(ProviderError, match="The model failed"):
        parse_responses_response(failed, "openai")
    with pytest.raises(ProviderError, match="no reason given"):
        parse_responses_response({"status": "failed"})
    with pytest.raises(ProviderError, match="plain text"):
        parse_responses_response({"error": "plain text"})
