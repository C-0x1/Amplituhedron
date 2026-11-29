"""Usage tracking and budgets: token and cost accounting, with a refusal before a call once a budget is spent.

:class:`UsageTracker` adds up the tokens of every answer it sees and converts them to US dollars with a price
table. The table :data:`PRICES` holds prices per million tokens, as ``(input, output)`` pairs. It contains
only the offline mock model by default: provider prices change, so real entries must be filled in from
the provider's current price list before costs are reported. A model without a price contributes zero cost,
and the report names it in ``unpriced_models`` so the total is never silently low.

:class:`TrackedClient` checks the budget before every request and records the answer after it, so an
exhausted budget stops further calls before they cost anything.

Examples
--------
>>> from amplituhedron.ai.messages import ChatResponse, Usage
>>> tracker = UsageTracker(budget_tokens=100, prices={"priced": (2.0, 8.0)})
>>> tracker.add(ChatResponse("hi", usage=Usage(1_000_000, 500_000), model="priced"))
>>> round(tracker.cost_usd, 2), tracker.total
(6.0, 1500000)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from amplituhedron.ai.client import ClientWrapper, SupportsComplete
from amplituhedron.ai.messages import ChatResponse, Message, ToolSpec
from amplituhedron.core.errors import AmplituhedronError, ValidationError

__all__ = ["PRICES", "BudgetExceeded", "TrackedClient", "UsageTracker", "usage_report"]

__features__ = ("AI07",)

# USD per million tokens, as (input, output). Editable defaults: check them against the current price list of
# each provider before trusting the reported costs. Only the offline mock model is priced by default.
PRICES: dict[str, tuple[float, float]] = {"mock-1": (0.0, 0.0)}

_PER_MILLION = 1_000_000


class BudgetExceeded(AmplituhedronError):
    """Raised before a request when the token or cost budget of a tracker is already spent."""


class UsageTracker:
    """Counts tokens and cost across requests, and enforces optional budgets.

    Parameters
    ----------
    budget_tokens
        The most input plus output tokens to spend, or ``None`` for no limit.
    budget_usd
        The most US dollars to spend, or ``None`` for no limit.
    prices
        A price table with the same layout as :data:`PRICES`; by default that table is used.
    """

    def __init__(
        self,
        budget_tokens: int | None = None,
        budget_usd: float | None = None,
        prices: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        if budget_tokens is not None and budget_tokens < 0:
            raise ValidationError("budget_tokens must not be negative")
        if budget_usd is not None and budget_usd < 0:
            raise ValidationError("budget_usd must not be negative")
        self.budget_tokens = budget_tokens
        self.budget_usd = budget_usd
        self.prices = dict(PRICES if prices is None else prices)
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.requests = 0
        self.unpriced_models: set[str] = set()

    @property
    def total(self) -> int:
        """Input plus output tokens spent so far."""
        return self.input_tokens + self.output_tokens

    def add(self, response: ChatResponse) -> None:
        """Record the usage of one answer. Recording never raises: the answer has already been paid for."""
        self.requests += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        price = self.prices.get(response.model)
        if price is None:
            self.unpriced_models.add(response.model or "(unnamed model)")
            return
        input_price, output_price = price
        self.cost_usd += (
            response.usage.input_tokens * input_price + response.usage.output_tokens * output_price
        ) / _PER_MILLION

    def check(self) -> None:
        """Raise :class:`BudgetExceeded` when a budget is already spent, so that no further request is sent.

        Raises
        ------
        BudgetExceeded
            If the tokens spent have reached ``budget_tokens`` or the cost has reached ``budget_usd``.
        """
        if self.budget_tokens is not None and self.total >= self.budget_tokens:
            raise BudgetExceeded(f"the token budget of {self.budget_tokens} is spent ({self.total} used)")
        if self.budget_usd is not None and self.cost_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"the cost budget of ${self.budget_usd:.4f} is spent (${self.cost_usd:.4f} used)"
            )

    def remaining(self) -> dict[str, float | int | None]:
        """What is left of each budget, or ``None`` for a budget that is not set. Never negative."""
        tokens = None if self.budget_tokens is None else max(0, self.budget_tokens - self.total)
        usd = None if self.budget_usd is None else max(0.0, self.budget_usd - self.cost_usd)
        return {"tokens": tokens, "usd": usd}


class TrackedClient(ClientWrapper):
    """A client that checks a :class:`UsageTracker` before each request and records each answer."""

    def __init__(self, client: SupportsComplete, tracker: UsageTracker) -> None:
        super().__init__(client)
        self.tracker = tracker

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Refuse with :class:`BudgetExceeded` when the budget is spent; otherwise ask and record."""
        self.tracker.check()
        response = self.client.complete(messages, tools, continuation, **overrides)
        self.tracker.add(response)
        return response


def usage_report(tracker: UsageTracker) -> dict[str, Any]:
    """A summary of the tracker that is safe to print or store.

    ``warning`` is set when some models have no price, because the cost is then a lower bound.
    """
    unpriced = sorted(tracker.unpriced_models)
    warning = None
    if unpriced:
        warning = "no price for " + ", ".join(unpriced) + ": their cost is counted as zero"
    return {
        "requests": tracker.requests,
        "input_tokens": tracker.input_tokens,
        "output_tokens": tracker.output_tokens,
        "total_tokens": tracker.total,
        "cost_usd": round(tracker.cost_usd, 6),
        "budget_tokens": tracker.budget_tokens,
        "budget_usd": tracker.budget_usd,
        "remaining": tracker.remaining(),
        "unpriced_models": unpriced,
        "warning": warning,
    }
