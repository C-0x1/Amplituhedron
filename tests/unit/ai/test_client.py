"""Unified chat client: round trips per provider, authentication, adaptation, errors and wrappers."""

from __future__ import annotations

import pytest

from amplituhedron.ai.client import ChatClient, ClientWrapper, get_client, reset_client
from amplituhedron.ai.config import AIConfig, load_ai_config
from amplituhedron.ai.messages import (
    ChatResponse,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    system,
    tool_result,
    user,
)
from amplituhedron.ai.transport import FakeTransport
from amplituhedron.core.errors import ValidationError

OPENAI_KEY = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
ANTHROPIC_KEY = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"
XAI_KEY = "xai-fakeKEY0123456789abcdefghijklmn"
TOOL = ToolSpec("count_cells", "Count cells.", {"type": "object", "properties": {"k": {"type": "integer"}}})
CONVERSATION = [system("Be careful."), user("How many cells does Gr+(2,4) have?")]


def chat_answer(text="There are 33 cells.", finish="stop", model="gpt-test-2026"):
    return {
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 6},
    }


def responses_answer(text="There are 33 cells.", identifier="resp_1"):
    return {
        "id": identifier,
        "status": "completed",
        "model": "gpt-test-2026",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 20, "output_tokens": 6},
    }


def anthropic_answer(text="There are 33 cells."):
    return {
        "model": "claude-test-2026",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 25, "output_tokens": 8},
    }


@pytest.fixture
def openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)

    def make(script, **overrides):
        transport = FakeTransport(script)
        return ChatClient(load_ai_config(**{"model": "gpt-test", **overrides}), transport), transport

    return make


def test_openai_chat_round_trip(openai):
    client, transport = openai([("/chat/completions", chat_answer())])
    response = client.complete(CONVERSATION, tools=[TOOL])
    request = transport.requests[0]
    assert request["method"] == "POST"
    assert request["url"].endswith("/chat/completions")
    assert request["url"] == "https://api.openai.com/v1/chat/completions"
    assert request["headers"] == {"Content-Type": "application/json", "Authorization": f"Bearer {OPENAI_KEY}"}
    assert request["timeout"] == 120
    assert request["payload"]["model"] == "gpt-test"
    assert request["payload"]["max_completion_tokens"] == 4096
    assert request["payload"]["messages"][0] == {"role": "system", "content": "Be careful."}
    assert request["payload"]["tools"][0]["function"]["name"] == "count_cells"
    assert "temperature" not in request["payload"]
    assert response.text == "There are 33 cells."
    assert (response.provider, response.model, response.usage) == ("openai", "gpt-test-2026", Usage(20, 6))


def test_anthropic_round_trip(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    transport = FakeTransport([("/v1/messages", anthropic_answer())])
    client = ChatClient(load_ai_config(model="claude-test", max_tokens=300), transport)
    response = client.complete(CONVERSATION, tools=[TOOL])
    request = transport.requests[0]
    assert request["url"] == "https://api.anthropic.com/v1/messages"
    assert request["headers"] == {
        "x-api-key": ANTHROPIC_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    assert request["payload"]["system"] == "Be careful."
    assert request["payload"]["max_tokens"] == 300
    assert request["payload"]["tools"][0]["input_schema"] == TOOL.parameters
    assert (response.text, response.provider, response.stop_reason) == (
        "There are 33 cells.",
        "anthropic",
        "end_turn",
    )
    assert response.usage == Usage(25, 8)


def test_xai_uses_the_chat_wire_at_its_own_base_url(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", XAI_KEY)
    transport = FakeTransport([("/chat/completions", chat_answer(model="grok-test"))])
    client = ChatClient(load_ai_config(model="grok-test"), transport)
    response = client.complete("hello")
    request = transport.requests[0]
    assert request["url"] == "https://api.x.ai/v1/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {XAI_KEY}"
    assert request["payload"]["max_completion_tokens"] == 4096
    assert request["payload"]["messages"] == [{"role": "user", "content": "hello"}]
    assert response.provider == "xai"


def test_compatible_server_needs_no_key_and_uses_max_tokens(monkeypatch):
    monkeypatch.setenv("AMPLITUHEDRON_AI_BASE_URL", "http://localhost:11434/v1")
    transport = FakeTransport([("/chat/completions", chat_answer()), ("/chat/completions", chat_answer())])
    client = ChatClient(load_ai_config(model="local-model"), transport)
    client.complete("hello")
    assert transport.requests[0]["url"] == "http://localhost:11434/v1/chat/completions"
    assert transport.requests[0]["headers"] == {"Content-Type": "application/json"}
    assert transport.requests[0]["payload"]["max_tokens"] == 4096
    monkeypatch.setenv("AMPLITUHEDRON_AI_API_KEY", "local-secret-token-1234")
    client.complete("hello")
    assert transport.requests[1]["headers"]["Authorization"] == "Bearer local-secret-token-1234"


def test_automatic_switch_to_the_responses_wire_is_remembered(openai):
    rejection = ProviderError(
        400, "This model is only supported in v1/responses and not in v1/chat/completions."
    )
    client, transport = openai(
        [
            ("/chat/completions", rejection),
            ("/responses", responses_answer("first", "resp_1")),
            ("/responses", responses_answer("second", "resp_2")),
        ]
    )
    first = client.complete(CONVERSATION)
    assert [r["url"] for r in transport.requests] == [
        "https://api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/responses",
    ]
    assert transport.requests[1]["payload"]["instructions"] == "Be careful."
    assert transport.requests[1]["payload"]["max_output_tokens"] == 4096
    assert (first.text, first.continuation, client.wire) == (
        "first",
        {"previous_response_id": "resp_1"},
        "responses",
    )
    call = ToolCall("call_1", "count_cells", {"k": 2})
    history = [*CONVERSATION, ChatResponse("", (call,)).as_message(), tool_result("call_1", "33")]
    second = client.complete(history, continuation=first.continuation)
    assert transport.requests[2]["url"].endswith("/responses")
    assert transport.requests[2]["payload"]["previous_response_id"] == "resp_1"
    assert transport.requests[2]["payload"]["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "33"}
    ]
    assert second.text == "second"


def test_configured_responses_wire_is_used_directly(openai):
    client, transport = openai([("/responses", responses_answer())], wire="responses")
    assert client.complete(CONVERSATION).text == "There are 33 cells."
    assert transport.requests[0]["url"] == "https://api.openai.com/v1/responses"


def test_missing_key_error_names_the_variable_and_sends_nothing():
    transport = FakeTransport([])
    client = ChatClient(AIConfig("openai", "gpt-test", "https://api.openai.com/v1", "chat"), transport)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY") as caught:
        client.complete("hello")
    assert caught.value.provider == "openai" and caught.value.retryable is False
    assert transport.requests == []
    anthropic = ChatClient(
        AIConfig("anthropic", "claude-test", "https://api.anthropic.com", "anthropic"), transport
    )
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        anthropic.complete("hello")


def test_output_limit_name_is_switched_once_when_rejected(openai):
    unsupported = ProviderError(
        400, "Unsupported parameter: 'max_completion_tokens' is not supported with this model."
    )
    client, transport = openai(
        [
            ("/chat/completions", unsupported),
            ("/chat/completions", chat_answer()),
            ("/chat/completions", chat_answer()),
        ]
    )
    client.complete("hello", max_tokens=50)
    assert "max_completion_tokens" in transport.requests[0]["payload"]
    assert transport.requests[1]["payload"]["max_tokens"] == 50
    assert "max_completion_tokens" not in transport.requests[1]["payload"]
    client.complete("again")
    assert "max_tokens" in transport.requests[2]["payload"] and client.token_param == "max_tokens"


def test_rejected_temperature_is_dropped_and_stays_dropped(openai):
    rejection = ProviderError(400, "Unsupported value: 'temperature' does not support 0.2 with this model.")
    client, transport = openai(
        [
            ("/chat/completions", rejection),
            ("/chat/completions", chat_answer()),
            ("/chat/completions", chat_answer()),
        ],
        temperature=0.2,
    )
    client.complete("hello")
    assert transport.requests[0]["payload"]["temperature"] == 0.2
    assert "temperature" not in transport.requests[1]["payload"]
    client.complete("again", temperature=0.9)
    assert "temperature" not in transport.requests[2]["payload"]


def test_each_adaptation_happens_at_most_once(openai):
    rejection = ProviderError(
        400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."
    )
    client, transport = openai([("/chat/completions", rejection), ("/chat/completions", rejection)])
    with pytest.raises(ProviderError, match="Unsupported parameter"):
        client.complete("hello")
    assert len(transport.requests) == 2


@pytest.mark.parametrize(
    "error",
    [
        ProviderError(401, "Incorrect API key provided."),
        ProviderError(500, "The server had an error; try v1/responses later."),
        ProviderError(400, "max_tokens is too large: this model supports at most 16384 completion tokens."),
        ProviderError(400, "Invalid 'messages[0].content': string too long."),
        ProviderError(400, "temperature must be at most 2."),
    ],
)
def test_other_errors_are_not_retried(openai, error):
    client, transport = openai([("/chat/completions", error)], temperature=0.5)
    with pytest.raises(ProviderError) as caught:
        client.complete("hello")
    assert len(transport.requests) == 1
    assert caught.value.status == error.status
    assert caught.value.provider == "openai"


def test_errors_are_labelled_with_provider_hint_and_retry_delay(openai):
    client, _ = openai([("/chat/completions", ProviderError(401, "Incorrect API key provided."))])
    with pytest.raises(ProviderError) as caught:
        client.complete("hello")
    assert str(caught.value) == (
        "openai (HTTP 401): Incorrect API key provided. "
        "(check the key in the environment variable OPENAI_API_KEY)"
    )
    assert OPENAI_KEY not in repr(caught.value)
    limited, _ = openai([("/chat/completions", ProviderError(429, "slow down", retry_after=4.0))])
    with pytest.raises(ProviderError) as caught:
        limited.complete("hello")
    assert (caught.value.retryable, caught.value.retry_after, caught.value.message) == (
        True,
        4.0,
        "slow down",
    )


def test_empty_answer_at_the_output_limit_advises_more_tokens(openai):
    client, _ = openai([("/chat/completions", chat_answer(text="", finish="length"))], max_tokens=64)
    with pytest.raises(ProviderError, match="max_tokens") as caught:
        client.complete("hello")
    assert "64" in caught.value.message and "AMPLITUHEDRON_AI_MAX_TOKENS" in caught.value.message
    partial, _ = openai([("/chat/completions", chat_answer(text="partial", finish="length"))])
    assert partial.complete("hello").truncated


def test_chat_convenience_and_per_call_overrides(openai):
    client, transport = openai(
        [("/chat/completions", chat_answer("short")), ("/chat/completions", chat_answer("other"))]
    )
    assert client.chat("What is Gr+(2,4)?", system="Answer in one line.") == "short"
    assert transport.requests[0]["payload"]["messages"] == [
        {"role": "system", "content": "Answer in one line."},
        {"role": "user", "content": "What is Gr+(2,4)?"},
    ]
    client.complete("x", model="gpt-other", max_tokens=9, temperature=0.0)
    payload = transport.requests[1]["payload"]
    assert (payload["model"], payload["max_completion_tokens"], payload["temperature"]) == (
        "gpt-other",
        9,
        0.0,
    )
    assert client.model == "gpt-test"


def test_invalid_calls_are_rejected_before_any_request(openai):
    client, transport = openai([])
    with pytest.raises(ValidationError, match="unknown override"):
        client.complete("hello", top_p=0.5)
    with pytest.raises(ValidationError, match="non-empty sequence"):
        client.complete([])
    with pytest.raises(ValidationError, match="non-empty sequence"):
        client.complete([{"role": "user", "content": "x"}])  # type: ignore[list-item]
    assert transport.requests == []


def test_model_is_discovered_once_when_none_is_configured(openai):
    listing = {"data": [{"id": "text-embedding-test"}, {"id": "gpt-6.1-terra"}]}
    script = [
        ("/models", listing),
        ("/chat/completions", chat_answer()),
        ("/chat/completions", chat_answer()),
    ]
    client, transport = openai(script, model="")
    client.complete("hello")
    client.complete("again")
    assert [r["method"] for r in transport.requests] == ["GET", "POST", "POST"]
    assert transport.requests[1]["payload"]["model"] == "gpt-6.1-terra"
    assert client.model == "gpt-6.1-terra"


def test_mock_wire_echoes_without_a_transport_request():
    transport = FakeTransport([])
    client = ChatClient(AIConfig("mock", "", "", "mock"), transport)
    response = client.complete("hello there")
    assert (response.text, response.provider, response.model) == ("[mock] hello there", "mock", "mock-1")
    assert client.auth_headers() == {}
    assert transport.requests == []
    assert load_ai_config().provider == "mock"
    assert ChatClient().chat("default configuration") == "[mock] default configuration"


def test_a_responder_requires_the_mock_wire(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(ValidationError, match="mock wire"):
        ChatClient(load_ai_config(model="m"), responder=object())  # type: ignore[arg-type]


def test_repr_shows_no_key(openai):
    client, _ = openai([])
    assert repr(client) == "ChatClient(provider='openai', model='gpt-test', wire='chat')"


def test_get_client_is_cached_until_reset():
    first = get_client()
    assert get_client() is first
    assert first.provider == "mock"
    reset_client()
    assert get_client() is not first


def test_client_wrapper_forwards_calls_and_attributes(openai):
    client, transport = openai(
        [("/chat/completions", chat_answer("one")), ("/chat/completions", chat_answer("two"))]
    )
    wrapper = ClientWrapper(ClientWrapper(client))
    assert wrapper.complete("hello", max_tokens=7).text == "one"
    assert transport.requests[0]["payload"]["max_completion_tokens"] == 7
    assert wrapper.chat("hello", system="s") == "two"
    assert wrapper.provider == "openai" and wrapper.config is client.config and wrapper.model == "gpt-test"
    with pytest.raises(AttributeError):
        _ = wrapper.no_such_attribute
    with pytest.raises(AttributeError):
        _ = ClientWrapper.__new__(ClientWrapper).client
