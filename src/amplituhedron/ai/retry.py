"""Retries with exponential back-off and deterministic jitter for retryable provider errors.

Only :class:`~amplituhedron.ai.messages.ProviderError` instances whose ``retryable`` flag is set are
repeated; every other error propagates at once. The jitter is drawn from a generator seeded per call, so a
retried sequence of delays is the same on every run, which keeps tests and notebooks reproducible.

Examples
--------
>>> delays = []
>>> calls = iter([ProviderError(503, "busy"), ProviderError(503, "busy"), "answer"])
>>> def flaky():
...     value = next(calls)
...     if isinstance(value, Exception):
...         raise value
...     return value
>>> with_retry(flaky, sleep=delays.append)
'answer'
>>> 0.5 <= delays[0] < 0.75, 1.0 <= delays[1] < 1.25
(True, True)
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from amplituhedron.ai.client import ClientWrapper, SupportsComplete
from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolSpec
from amplituhedron.core.errors import ValidationError

__all__ = ["JITTER_LIMIT", "RetryingClient", "backoff_delays", "with_retry"]

__features__ = ("AI06",)

T = TypeVar("T")

JITTER_LIMIT = 0.25


def backoff_delays(
    attempts: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    jitter_seed: int = 0,
) -> list[float]:
    """The delays that :func:`with_retry` would wait before each retry, for a sequence that keeps failing.

    The delay before retry ``n`` (counting from 1) is ``base_delay * 2 ** (n - 1)``, capped at
    ``max_delay``, plus a jitter drawn uniformly from ``[0, 0.25)`` by a generator seeded with
    ``jitter_seed``.

    Examples
    --------
    >>> first, second = backoff_delays(attempts=3, jitter_seed=0)
    >>> 0.5 <= first < 0.75, 1.0 <= second < 1.25
    (True, True)
    """
    _check(attempts, base_delay, max_delay)
    rng = random.Random(jitter_seed)
    return [
        min(max_delay, base_delay * 2 ** (n - 1)) + rng.uniform(0.0, JITTER_LIMIT) for n in range(1, attempts)
    ]


def _check(attempts: int, base_delay: float, max_delay: float) -> None:
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValidationError("attempts must be a positive integer")
    if base_delay < 0 or max_delay < 0:
        raise ValidationError("delays must not be negative")


def with_retry(
    fn: Callable[[], T],
    attempts: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep: Callable[[float], Any] = time.sleep,
    jitter_seed: int = 0,
) -> T:
    """Call ``fn()`` and retry it when it raises a retryable :class:`ProviderError`.

    Each retry waits for the back-off delay of :func:`backoff_delays`. When the provider sent a
    ``retry_after`` value, the wait is at least that long. A non-retryable error is raised immediately, and
    after the last attempt the last error is raised.

    Parameters
    ----------
    fn
        A zero-argument callable.
    attempts
        The total number of calls, including the first.
    sleep
        The function that waits; tests pass a recorder instead of :func:`time.sleep`.

    Raises
    ------
    ValidationError
        If ``attempts`` is not a positive integer or a delay is negative.
    ProviderError
        The last error, when every attempt failed.
    """
    _check(attempts, base_delay, max_delay)
    delays = backoff_delays(attempts, base_delay, max_delay, jitter_seed)
    for attempt in range(attempts):
        try:
            return fn()
        except ProviderError as error:
            if not error.retryable or attempt == attempts - 1:
                raise
            wait = delays[attempt]
            if error.retry_after is not None:
                wait = max(wait, error.retry_after)
            sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


class RetryingClient(ClientWrapper):
    """A client whose requests are retried with :func:`with_retry`.

    Keyword arguments (``attempts``, ``base_delay``, ``max_delay``, ``sleep``, ``jitter_seed``) are passed
    to :func:`with_retry` on every request.
    """

    def __init__(self, client: SupportsComplete, **retry_options: Any) -> None:
        super().__init__(client)
        unknown = sorted(set(retry_options) - {"attempts", "base_delay", "max_delay", "sleep", "jitter_seed"})
        if unknown:
            raise ValidationError(f"unknown retry option(s) {unknown}")
        _check(
            retry_options.get("attempts", 4),
            retry_options.get("base_delay", 0.5),
            retry_options.get("max_delay", 8.0),
        )
        self.retry_options = dict(retry_options)

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Send the request, retrying retryable provider errors."""
        return with_retry(
            lambda: self.client.complete(messages, tools, continuation, **overrides),
            **self.retry_options,
        )
