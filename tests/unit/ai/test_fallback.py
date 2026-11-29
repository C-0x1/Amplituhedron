"""Fallback chain: order, error recording, continuations, total failure and the environment builder."""

from __future__ import annotations

import pytest

from amplituhedron.ai.fallback import FallbackClient, fallback_from_env
from amplituhedron.ai.messages import ChatResponse, ProviderError, user
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError

OPENAI_KEY = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
ANTHROPIC_KEY = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"


class Recorder:
    """A client that records its arguments and answers with a fixed response or raises a fixed error."""

    provider = "recorder"

    def __init__(self, outcome, name="recorder"):
        self.outcome = outcome
        self.name = name
        self.seen = []

    def complete(self, messages, tools=None, continuation=None, **overrides):
        self.seen.append((continuation, overrides))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def chat(self, prompt, system=None):
        return self.complete(prompt).text


def test_answers_from_the_second_client_and_lists_the_first_error():
    first = mock_client(script=[ProviderError(503, "first is busy", provider="first")])
    second = mock_client(script=["from the second"])
    chain = FallbackClient([first, second])
    response = chain.complete("hello")
    assert response.text == "from the second"
    assert response.provider == "mock"
    assert len(chain.last_errors) == 1
    assert chain.last_errors[0].status == 503
    assert chain.last_errors[0].message == "first is busy"


def test_the_first_answer_wins_and_no_error_is_recorded():
    second = Recorder(ChatResponse("unused"))
    chain = FallbackClient([Recorder(ChatResponse("first answer", provider="first")), second])
    assert chain.complete("x").text == "first answer"
    assert chain.last_errors == []
    assert second.seen == []


def test_provider_names_are_kept_on_the_answer():
    chain = FallbackClient(
        [Recorder(ProviderError(500, "down")), Recorder(ChatResponse("ok", provider="second-provider"))]
    )
    assert chain.complete("x").provider == "second-provider"


def test_errors_are_reset_on_each_call():
    flaky = Recorder(ProviderError(500, "down"))
    chain = FallbackClient([flaky, Recorder(ChatResponse("ok"))])
    chain.complete("first")
    assert len(chain.last_errors) == 1
    flaky.outcome = ChatResponse("back again")
    chain.complete("second")
    assert chain.last_errors == []


def test_a_continuation_goes_only_to_the_first_client():
    first = Recorder(ProviderError(500, "down"))
    second = Recorder(ChatResponse("ok"))
    FallbackClient([first, second]).complete(
        "x", continuation={"previous_response_id": "resp_1"}, max_tokens=7
    )
    assert second.seen == [(None, {"max_tokens": 7})]
    healthy = Recorder(ChatResponse("ok"))
    FallbackClient([healthy]).complete("y", continuation={"previous_response_id": "resp_2"})
    assert healthy.seen == [({"previous_response_id": "resp_2"}, {})]


def test_non_provider_errors_propagate_without_trying_the_next_client():
    second = Recorder(ChatResponse("never"))
    chain = FallbackClient([Recorder(ValueError("programming error")), second])
    with pytest.raises(ValueError, match="programming error"):
        chain.complete("x")
    assert second.seen == []


def test_total_failure_raises_a_summary_with_the_retry_flag_of_the_failures():
    retryable = FallbackClient(
        [
            Recorder(ProviderError(429, "slow", provider="a")),
            Recorder(ProviderError(503, "busy", provider="b")),
        ]
    )
    with pytest.raises(ProviderError) as caught:
        retryable.complete("x")
    assert "a: slow; b: busy" in caught.value.message
    assert caught.value.retryable is True
    assert caught.value.provider == "fallback"
    assert len(retryable.last_errors) == 2
    mixed = FallbackClient([Recorder(ProviderError(429, "slow")), Recorder(ProviderError(401, "bad key"))])
    with pytest.raises(ProviderError) as caught:
        mixed.complete("x")
    assert caught.value.retryable is False


def test_an_empty_chain_is_rejected():
    with pytest.raises(ValidationError, match="at least one client"):
        FallbackClient([])


def test_chat_and_provider_attribute_follow_the_first_client():
    chain = FallbackClient([mock_client(), mock_client(script=["never"])])
    assert chain.chat("ping", system="be brief") == "[mock] ping"
    assert chain.provider == "mock"
    assert FallbackClient([Recorder(ChatResponse("x"))]).provider == "recorder"
    assert FallbackClient([object()]).provider == ""  # type: ignore[list-item]


def test_fallback_from_env_builds_one_client_per_configured_key(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "AMPLITUHEDRON_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    monkeypatch.setenv("AMPLITUHEDRON_AI_MODEL", "shared-model")
    chain = fallback_from_env()
    assert [client.provider for client in chain.clients] == ["openai", "anthropic"]
    assert all(client.model == "shared-model" for client in chain.clients)


def test_fallback_from_env_without_keys_is_offline(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    chain = fallback_from_env()
    assert [client.provider for client in chain.clients] == ["mock"]
    assert chain.complete("offline please").text == "[mock] offline please"


def test_fallback_from_env_has_xai_last(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "xai-fakeKEY0123456789abcdefghijklmn")
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    assert [client.provider for client in fallback_from_env().clients] == ["openai", "xai"]


def test_user_messages_reach_the_fallback_unchanged():
    recorder = Recorder(ChatResponse("ok"))
    FallbackClient([recorder]).complete([user("exact text")])
    assert recorder.seen == [(None, {})]
