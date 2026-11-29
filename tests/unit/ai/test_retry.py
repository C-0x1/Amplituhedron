"""Retries: back-off delays, jitter bounds, retry-after, immediate failure and the retrying client."""

from __future__ import annotations

import pytest

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.config import AIConfig
from amplituhedron.ai.messages import ChatResponse, ProviderError
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.retry import JITTER_LIMIT, RetryingClient, backoff_delays, with_retry
from amplituhedron.core.errors import ValidationError


class Flaky:
    """A callable that raises the scripted errors and then returns a value."""

    def __init__(self, failures, value="answer"):
        self.failures = list(failures)
        self.value = value
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.value


def test_succeeds_on_the_third_attempt_with_back_off_delays():
    delays = []
    flaky = Flaky([ProviderError(503, "busy"), ProviderError(429, "slow")])
    assert with_retry(flaky, sleep=delays.append, jitter_seed=5) == "answer"
    assert flaky.calls == 3
    assert len(delays) == 2
    assert 0.5 <= delays[0] < 0.5 + JITTER_LIMIT
    assert 1.0 <= delays[1] < 1.0 + JITTER_LIMIT


def test_delays_are_deterministic_for_a_given_seed():
    assert backoff_delays(4, 0.5, 8.0, jitter_seed=3) == backoff_delays(4, 0.5, 8.0, jitter_seed=3)
    assert backoff_delays(4, 0.5, 8.0, jitter_seed=3) != backoff_delays(4, 0.5, 8.0, jitter_seed=4)
    assert len(backoff_delays(4)) == 3
    assert backoff_delays(1) == []


def test_delays_are_capped_at_max_delay():
    delays = backoff_delays(attempts=8, base_delay=1.0, max_delay=3.0, jitter_seed=0)
    assert all(d < 3.0 + JITTER_LIMIT for d in delays)
    assert delays[-1] >= 3.0


def test_retry_after_is_a_floor_for_the_wait():
    delays = []
    flaky = Flaky([ProviderError(429, "slow", retry_after=10.0)])
    with_retry(flaky, sleep=delays.append)
    assert delays == [10.0]


def test_retry_after_below_the_back_off_does_not_shorten_it():
    delays = []
    flaky = Flaky([ProviderError(429, "slow", retry_after=0.01)])
    with_retry(flaky, sleep=delays.append, jitter_seed=0)
    assert 0.5 <= delays[0] < 0.5 + JITTER_LIMIT


def test_a_non_retryable_error_is_raised_at_once():
    delays = []
    flaky = Flaky([ProviderError(401, "bad key")])
    with pytest.raises(ProviderError, match="bad key"):
        with_retry(flaky, sleep=delays.append)
    assert flaky.calls == 1
    assert delays == []


def test_a_non_provider_exception_is_never_retried():
    calls = []

    def broken():
        calls.append(1)
        raise ValueError("bug in caller")

    with pytest.raises(ValueError):
        with_retry(broken, sleep=lambda _: None)
    assert len(calls) == 1


def test_the_last_error_is_raised_when_every_attempt_fails():
    delays = []
    flaky = Flaky([ProviderError(500, f"failure {n}") for n in range(5)])
    with pytest.raises(ProviderError, match="failure 3"):
        with_retry(flaky, attempts=4, sleep=delays.append)
    assert flaky.calls == 4
    assert len(delays) == 3


def test_invalid_options_are_rejected():
    with pytest.raises(ValidationError, match="attempts"):
        with_retry(lambda: 1, attempts=0)
    with pytest.raises(ValidationError, match="attempts"):
        with_retry(lambda: 1, attempts=True)
    with pytest.raises(ValidationError, match="negative"):
        backoff_delays(4, base_delay=-1.0)


def test_retrying_client_repeats_a_flaky_provider_and_passes_overrides():
    class FlakyClient:
        def __init__(self):
            self.calls = []
            self.config = None

        def complete(self, messages, tools=None, continuation=None, **overrides):
            self.calls.append(overrides)
            if len(self.calls) < 2:
                raise ProviderError(503, "temporarily busy")
            return ChatResponse("recovered", provider="flaky")

        def chat(self, prompt, system=None):
            return self.complete([]).text

    inner = FlakyClient()
    delays = []
    client = RetryingClient(inner, sleep=delays.append, attempts=3)
    response = client.complete("hello", max_tokens=12)
    assert response.text == "recovered"
    assert inner.calls == [{"max_tokens": 12}, {"max_tokens": 12}]
    assert len(delays) == 1
    assert client.retry_options == {"sleep": delays.append, "attempts": 3}


def test_retrying_client_forwards_attributes_and_rejects_unknown_options():
    inner = mock_client()
    client = RetryingClient(inner, attempts=2, sleep=lambda _: None)
    assert client.provider == "mock"
    assert client.chat("ping") == "[mock] ping"
    with pytest.raises(ValidationError, match="unknown retry option"):
        RetryingClient(inner, retries=9)
    with pytest.raises(ValidationError, match="attempts"):
        RetryingClient(inner, attempts=0)


def test_retrying_client_wraps_a_real_chat_client():
    config = AIConfig("mock", "mock-1", "", "mock")
    client = RetryingClient(ChatClient(config), sleep=lambda _: None)
    assert client.complete("through the wrapper").text == "[mock] through the wrapper"
