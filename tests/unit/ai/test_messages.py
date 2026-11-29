"""Message types: immutability, hashing, validation, usage arithmetic, round trips and provider errors."""

from __future__ import annotations

import dataclasses
import json

import pytest

from amplituhedron.ai.messages import (
    ROLES,
    ChatResponse,
    Message,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    assistant,
    system,
    tool_result,
    user,
)
from amplituhedron.core.errors import AmplituhedronError, ValidationError

SCHEMA = {"type": "object", "properties": {"k": {"type": "integer"}}, "required": ["k"]}


def test_dataclasses_are_frozen():
    spec = ToolSpec("count_cells", "Count cells.", SCHEMA)
    call = ToolCall("call_1", "count_cells", {"k": 2})
    message = user("hello")
    response = ChatResponse("hi")
    for obj, attribute in (
        (spec, "name"),
        (call, "id"),
        (message, "content"),
        (Usage(), "input_tokens"),
        (response, "text"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, attribute, "changed")


def test_dataclasses_are_hashable_even_with_dictionary_fields():
    spec = ToolSpec("count_cells", "Count cells.", SCHEMA)
    call = ToolCall("call_1", "count_cells", {"k": 2, "n": 4})
    message = assistant("", [call])
    response = ChatResponse(
        "hi", (call,), Usage(3, 4), "m", "mock", "stop", {"previous_response_id": "r1"}, {"id": "r1"}
    )
    assert len({spec, call, message, Usage(1, 2), response}) == 5
    assert hash(call) == hash(ToolCall("call_1", "count_cells", {"k": 2, "n": 4}))
    assert call == ToolCall("call_1", "count_cells", {"n": 4, "k": 2})
    assert call != ToolCall("call_1", "count_cells", {"k": 3, "n": 4})


def test_usage_addition_and_sum():
    assert Usage(10, 5) + Usage(1, 2) == Usage(11, 7)
    assert sum([Usage(1, 1), Usage(2, 3), Usage(4, 5)]) == Usage(7, 9)
    assert Usage(7, 9).total == 16
    assert Usage() == Usage(0, 0)
    with pytest.raises(TypeError):
        Usage(1, 1) + 3
    with pytest.raises(TypeError):
        3 + Usage(1, 1)


def test_helpers_build_the_four_roles():
    call = ToolCall("call_9", "f", {})
    messages = [system("s"), user("u"), assistant("a", [call]), tool_result("call_9", '{"ok": true}')]
    assert tuple(m.role for m in messages) == ROLES
    assert messages[2].tool_calls == (call,)
    assert messages[3].tool_call_id == "call_9"
    assert assistant("plain").tool_calls == ()


def test_message_validation():
    call = ToolCall("call_1", "f", {})
    with pytest.raises(ValidationError, match="role"):
        Message("developer", "x")
    with pytest.raises(ValidationError, match="string"):
        Message("user", 3)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="assistant"):
        Message("user", "x", (call,))
    with pytest.raises(ValidationError, match="id of the call"):
        Message("tool", "x")
    with pytest.raises(ValidationError, match="tool_call_id"):
        Message("user", "x", (), "call_1")
    with pytest.raises(ValidationError, match="ToolCall"):
        Message("assistant", "x", ({"id": "call_1"},))  # type: ignore[arg-type]


def test_tool_spec_validation_and_default_schema():
    assert ToolSpec("ok_name-1", "d").parameters == {"type": "object", "properties": {}}
    with pytest.raises(ValidationError, match="tool name"):
        ToolSpec("has space", "d")
    with pytest.raises(ValidationError, match="tool name"):
        ToolSpec("x" * 65, "d")
    with pytest.raises(ValidationError, match="dictionary"):
        ToolSpec("f", "d", ["not", "a", "schema"])  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="object"):
        ToolSpec("f", "d", {"type": "array"})


def test_tool_spec_copies_its_schema():
    schema = {"type": "object", "properties": {}}
    spec = ToolSpec("f", "d", schema)
    schema["properties"] = {"changed": {}}
    assert spec.parameters == {"type": "object", "properties": {}}


def test_message_and_response_round_trip_through_json():
    call = ToolCall("call_1", "count_cells", {"k": 2, "n": 4})
    for message in (system("s"), user("u"), assistant("thinking", [call]), tool_result("call_1", "33")):
        assert Message.from_dict(json.loads(json.dumps(message.to_dict()))) == message
    response = ChatResponse(
        "text", (call,), Usage(3, 4), "m", "openai", "tool_calls", {"previous_response_id": "r"}, {"id": "r"}
    )
    data = response.to_dict()
    assert "raw" not in data
    restored = ChatResponse.from_dict(json.loads(json.dumps(data)))
    assert restored == dataclasses.replace(response, raw={})
    assert ChatResponse.from_dict(response.to_dict(include_raw=True)) == response


def test_response_helpers():
    call = ToolCall("call_1", "f", {})
    response = ChatResponse("", [call], stop_reason="tool_calls")  # type: ignore[arg-type]
    assert response.tool_calls == (call,)
    assert response.as_message() == assistant("", [call])
    assert not response.truncated
    assert ChatResponse("", stop_reason="length").truncated
    assert ChatResponse("", stop_reason="max_tokens").truncated
    assert "raw" not in repr(ChatResponse("x", raw={"secret": 1}))


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (408, True),
        (409, True),
        (429, True),
        (500, True),
        (503, True),
        (400, False),
        (401, False),
        (404, False),
        (None, False),
    ],
)
def test_provider_error_retryable_follows_the_status(status, retryable):
    assert ProviderError(status, "problem").retryable is retryable


def test_provider_error_fields_and_text():
    error = ProviderError(429, "slow down", provider="openai", retry_after=2.5)
    assert isinstance(error, AmplituhedronError)
    assert (error.status, error.message, error.provider, error.retry_after) == (
        429,
        "slow down",
        "openai",
        2.5,
    )
    assert str(error) == "openai (HTTP 429): slow down"
    assert str(ProviderError(None, "no key")) == "provider: no key"
    assert ProviderError(400, "x", retryable=True).retryable is True
    assert ProviderError(None, "network", retryable=True).retryable is True
