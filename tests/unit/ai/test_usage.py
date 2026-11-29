"""Usage tracking: budgets, refusal before a request, cost with a known price, unpriced models and reports."""

from __future__ import annotations

import pytest

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.config import load_ai_config
from amplituhedron.ai.messages import ChatResponse, Usage, user
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.transport import FakeTransport
from amplituhedron.ai.usage import PRICES, BudgetExceeded, TrackedClient, UsageTracker, usage_report
from amplituhedron.core.errors import AmplituhedronError, ValidationError

PRICED = {"priced-model": (2.0, 8.0)}


def answer(input_tokens, output_tokens, model="priced-model"):
    return ChatResponse("text", usage=Usage(input_tokens, output_tokens), model=model)


def test_budget_exceeded_is_a_library_error():
    assert issubclass(BudgetExceeded, AmplituhedronError)


def test_tokens_accumulate_and_the_budget_stops_the_next_request():
    tracker = UsageTracker(budget_tokens=100, prices=PRICED)
    tracker.add(answer(60, 30))
    assert tracker.total == 90
    tracker.check()
    tracker.add(answer(20, 5))
    assert tracker.total == 115
    with pytest.raises(BudgetExceeded, match="token budget of 100 is spent"):
        tracker.check()


def test_tracked_client_refuses_before_the_request_is_sent(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-Zx9fakeKEY0123456789abcdefQRST")
    answer_json = {
        "model": "gpt-test",
        "choices": [{"message": {"content": "a"}}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 40},
    }
    transport = FakeTransport([("/chat/completions", answer_json)])
    client = ChatClient(load_ai_config(model="gpt-test"), transport)
    tracker = UsageTracker(budget_tokens=100, prices={"gpt-test": (1.0, 1.0)})
    tracked = TrackedClient(client, tracker)
    assert tracked.complete("first").text == "a"
    assert tracker.total == 120
    with pytest.raises(BudgetExceeded):
        tracked.complete("second")
    assert len(transport.requests) == 1


def test_cost_uses_the_price_per_million_tokens():
    tracker = UsageTracker(prices=PRICED)
    tracker.add(answer(1_000_000, 500_000))
    assert tracker.cost_usd == pytest.approx(2.0 + 4.0)
    tracker.add(answer(250_000, 0))
    assert tracker.cost_usd == pytest.approx(6.0 + 0.5)
    assert tracker.requests == 2
    assert tracker.unpriced_models == set()


def test_cost_budget_is_enforced_separately_from_tokens():
    tracker = UsageTracker(budget_usd=1.0, prices=PRICED)
    tracker.add(answer(250_000, 0))
    tracker.check()
    tracker.add(answer(250_000, 0))
    with pytest.raises(BudgetExceeded, match=r"cost budget of \$1.0000 is spent"):
        tracker.check()


def test_unpriced_models_count_zero_and_are_reported():
    tracker = UsageTracker(prices=PRICED)
    tracker.add(answer(1000, 1000, model="mystery-model"))
    tracker.add(answer(1000, 0, model=""))
    assert tracker.cost_usd == 0.0
    assert tracker.total == 3000
    assert tracker.unpriced_models == {"mystery-model", "(unnamed model)"}


def test_remaining_reports_what_is_left_and_never_goes_negative():
    tracker = UsageTracker(budget_tokens=50, budget_usd=0.5, prices=PRICED)
    assert tracker.remaining() == {"tokens": 50, "usd": 0.5}
    tracker.add(answer(30, 0))
    assert tracker.remaining()["tokens"] == 20
    tracker.add(answer(100, 0))
    assert tracker.remaining()["tokens"] == 0
    tracker.add(answer(1_000_000, 0))
    assert tracker.remaining() == {"tokens": 0, "usd": 0.0}
    unlimited = UsageTracker(prices=PRICED)
    assert unlimited.remaining() == {"tokens": None, "usd": None}


def test_add_never_raises_even_when_the_budget_is_exceeded():
    tracker = UsageTracker(budget_tokens=1, prices=PRICED)
    tracker.add(answer(500, 500))
    assert tracker.total == 1000


def test_negative_budgets_are_rejected():
    with pytest.raises(ValidationError, match="budget_tokens"):
        UsageTracker(budget_tokens=-1)
    with pytest.raises(ValidationError, match="budget_usd"):
        UsageTracker(budget_usd=-0.1)


def test_default_price_table_prices_only_the_mock_model():
    assert PRICES == {"mock-1": (0.0, 0.0)}
    tracker = UsageTracker()
    tracker.add(ChatResponse("x", usage=Usage(5, 5), model="mock-1"))
    assert tracker.cost_usd == 0.0 and tracker.unpriced_models == set()


def test_tracked_client_records_mock_answers():
    tracker = UsageTracker()
    client = TrackedClient(mock_client(), tracker)
    response = client.complete([user("one two three")])
    assert response.text == "[mock] one two three"
    assert tracker.requests == 1
    assert tracker.total == response.usage.input_tokens + response.usage.output_tokens
    assert client.provider == "mock"


def test_usage_report_summarises_the_tracker():
    tracker = UsageTracker(budget_tokens=1000, budget_usd=5.0, prices=PRICED)
    tracker.add(answer(1_000_000, 0, model="priced-model"))
    tracker.add(answer(10, 10, model="unknown-one"))
    report = usage_report(tracker)
    assert report == {
        "requests": 2,
        "input_tokens": 1_000_010,
        "output_tokens": 10,
        "total_tokens": 1_000_020,
        "cost_usd": 2.0,
        "budget_tokens": 1000,
        "budget_usd": 5.0,
        "remaining": {"tokens": 0, "usd": 3.0},
        "unpriced_models": ["unknown-one"],
        "warning": "no price for unknown-one: their cost is counted as zero",
    }


def test_usage_report_without_warnings_or_budgets():
    report = usage_report(UsageTracker(prices=PRICED))
    assert report["warning"] is None
    assert report["budget_tokens"] is None and report["remaining"] == {"tokens": None, "usd": None}
    assert report["cost_usd"] == 0.0
