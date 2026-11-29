"""Chat Completions wire: golden request payloads, message encoding and response parsing."""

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
from amplituhedron.ai.wire_openai_chat import (
    CHAT_PATH,
    build_chat_request,
    decode_tool_arguments,
    encode_chat_messages,
    parse_chat_response,
)
from amplituhedron.core.errors import ValidationError

SCHEMA = {
    "type": "object",
    "properties": {"k": {"type": "integer"}, "n": {"type": "integer"}},
    "required": ["k", "n"],
}
TOOL = ToolSpec("count_cells", "Count the positroid cells of Gr+(k,n).", SCHEMA)
CONVERSATION = [system("You are a careful assistant."), user("How many cells does Gr+(2,4) have?")]


def test_golden_request_for_system_user_and_one_tool():
    path, payload = build_chat_request("gpt-test", CONVERSATION, tools=[TOOL], max_tokens=512)
    assert path == CHAT_PATH == "/chat/completions"
    assert payload == {
        "model": "gpt-test",
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": "How many cells does Gr+(2,4) have?"},
        ],
        "max_completion_tokens": 512,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "count_cells",
                    "description": "Count the positroid cells of Gr+(k,n).",
                    "parameters": SCHEMA,
                },
            }
        ],
    }
    json.dumps(payload)


def test_temperature_is_omitted_when_none_and_sent_otherwise():
    assert "temperature" not in build_chat_request("m", CONVERSATION)[1]
    assert build_chat_request("m", CONVERSATION, temperature=0.0)[1]["temperature"] == 0.0
    assert build_chat_request("m", CONVERSATION, temperature=0.7)[1]["temperature"] == 0.7


def test_token_parameter_name_stream_flag_and_defaults():
    default = build_chat_request("m", CONVERSATION)[1]
    assert default["max_completion_tokens"] == 4096
    assert "tools" not in default and "stream" not in default
    legacy = build_chat_request("m", CONVERSATION, max_tokens=100, token_param="max_tokens", stream=True)[1]
    assert legacy["max_tokens"] == 100 and "max_completion_tokens" not in legacy
    assert legacy["stream"] is True
    assert "tools" not in build_chat_request("m", CONVERSATION, tools=[])[1]


def test_invalid_requests_are_rejected():
    with pytest.raises(ValidationError, match="token_param"):
        build_chat_request("m", CONVERSATION, token_param="max_output_tokens")
    with pytest.raises(ValidationError, match="at least one message"):
        build_chat_request("m", [])


def test_tool_calls_and_tool_results_are_encoded():
    call = ToolCall("call_abc", "count_cells", {"k": 2, "n": 4})
    encoded = encode_chat_messages(
        [user("count"), assistant("", [call]), tool_result("call_abc", '{"ok": true, "result": 33}')]
    )
    assert encoded == [
        {"role": "user", "content": "count"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "count_cells", "arguments": '{"k": 2, "n": 4}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "content": '{"ok": true, "result": 33}'},
    ]
    with_text = encode_chat_messages([assistant("Let me count.", [call])])
    assert with_text[0]["content"] == "Let me count."


CANNED = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "model": "gpt-test-2026",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "count_cells", "arguments": '{"k": 2, "n": 4}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 81, "completion_tokens": 17, "total_tokens": 98},
}


def test_parse_canned_response_with_one_tool_call():
    response = parse_chat_response(CANNED, "openai")
    assert response.text == ""
    assert response.tool_calls == (ToolCall("call_abc", "count_cells", {"k": 2, "n": 4}),)
    assert response.usage == Usage(81, 17)
    assert response.model == "gpt-test-2026"
    assert response.provider == "openai"
    assert response.stop_reason == "tool_calls"
    assert response.continuation is None
    assert response.raw == CANNED


def test_parse_plain_text_and_provider_label():
    data = {
        "model": "grok-test",
        "choices": [
            {"message": {"role": "assistant", "content": "There are 33 cells."}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6},
    }
    response = parse_chat_response(data, "xai")
    assert (response.text, response.provider, response.stop_reason) == ("There are 33 cells.", "xai", "stop")
    assert response.tool_calls == ()


def test_parse_tolerates_missing_usage_content_parts_refusals_and_missing_ids():
    parts = {
        "choices": [
            {"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, "junk"]}}
        ]
    }
    assert parse_chat_response(parts).text == "ab"
    assert parse_chat_response(parts).usage == Usage(0, 0)
    assert parse_chat_response(parts).stop_reason is None
    refusal = {
        "choices": [
            {"message": {"content": None, "refusal": "I cannot help with that."}, "finish_reason": "stop"}
        ]
    }
    assert parse_chat_response(refusal).text == "I cannot help with that."
    no_id = {
        "choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": ""}}]}}],
        "usage": None,
    }
    assert parse_chat_response(no_id).tool_calls == (ToolCall("call_1", "f", {}),)


def test_malformed_tool_arguments_raise_provider_error():
    broken = json.loads(json.dumps(CANNED))
    broken["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"k": 2, "n": '
    with pytest.raises(ProviderError, match="count_cells") as caught:
        parse_chat_response(broken, "openai")
    assert caught.value.provider == "openai"
    assert caught.value.retryable is False
    broken["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
    with pytest.raises(ProviderError, match="not a JSON object"):
        parse_chat_response(broken, "openai")


def test_decode_tool_arguments_accepts_objects_and_blank_input():
    assert decode_tool_arguments({"k": 1}, "openai", "f") == {"k": 1}
    assert decode_tool_arguments(None, "openai", "f") == {}
    assert decode_tool_arguments("   ", "openai", "f") == {}
    with pytest.raises(ProviderError):
        decode_tool_arguments(17, "openai", "f")


@pytest.mark.parametrize("data", [{}, {"choices": []}, {"choices": None}, {"choices": ["text"]}])
def test_answers_without_choices_raise_provider_error(data):
    with pytest.raises(ProviderError, match="no choices"):
        parse_chat_response(data, "openai")
