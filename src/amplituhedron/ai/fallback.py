"""A chain of clients that falls back to the next provider when one fails.

:class:`FallbackClient` asks its clients in order. Only :class:`~amplituhedron.ai.messages.ProviderError`
moves on to the next client; a programming error propagates at once. The answer carries the provider that
produced it (``ChatResponse.provider``), and the errors of the clients that failed before it are kept in
:attr:`FallbackClient.last_errors` for the current call.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> chain = FallbackClient([mock_client(script=[ProviderError(503, "busy")]), mock_client()])
>>> chain.complete("hello").text
'[mock] hello'
>>> [error.status for error in chain.last_errors]
[503]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from amplituhedron.ai.client import ChatClient, SupportsComplete, _chat
from amplituhedron.ai.config import load_ai_config
from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolSpec
from amplituhedron.ai.secrets import get_key
from amplituhedron.core.errors import ValidationError

__all__ = ["FallbackClient", "fallback_from_env"]

__features__ = ("AI09",)


class FallbackClient:
    """Tries each client in turn until one answers.

    Parameters
    ----------
    clients
        At least one client. Each needs ``complete``, ``chat`` and the attributes of a
        :class:`~amplituhedron.ai.client.ChatClient`.

    Attributes
    ----------
    last_errors
        The :class:`ProviderError` of every client that failed during the most recent call, in order.
    """

    def __init__(self, clients: Sequence[SupportsComplete]) -> None:
        self.clients = list(clients)
        if not self.clients:
            raise ValidationError("a fallback chain needs at least one client")
        self.last_errors: list[ProviderError] = []

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Answer from the first client that succeeds.

        A continuation belongs to the provider that issued it, so it is passed only to the first client
        that is asked and is dropped for the others.

        Raises
        ------
        ProviderError
            When every client failed. Its ``retryable`` flag is set only when every failure was retryable.
        """
        self.last_errors = []
        for position, client in enumerate(self.clients):
            try:
                return client.complete(messages, tools, continuation if position == 0 else None, **overrides)
            except ProviderError as error:
                self.last_errors.append(error)
        summary = "; ".join(f"{error.provider or 'provider'}: {error.message}" for error in self.last_errors)
        retryable = all(error.retryable for error in self.last_errors)
        raise ProviderError(None, f"every provider failed ({summary})", retryable, "fallback")

    def chat(self, prompt: str, system: str | None = None) -> str:
        """Answer one prompt, optionally under a system instruction, and return the text."""
        return _chat(self, prompt, system)

    @property
    def provider(self) -> str:
        """The provider of the first client in the chain."""
        return str(getattr(self.clients[0], "provider", ""))


def fallback_from_env() -> FallbackClient:
    """A chain with one client for every provider whose key is set, in the order openai, anthropic, xai.

    When no key is set the chain holds a single mock client, so the call still works offline. Each client
    is built from the environment with the provider forced, so the model variable applies to all of them.
    """
    clients: list[SupportsComplete] = []
    for provider in ("openai", "anthropic", "xai"):
        if get_key(provider) is not None:
            clients.append(ChatClient(load_ai_config(provider=provider)))
    if not clients:
        clients.append(ChatClient(load_ai_config(provider="mock")))
    return FallbackClient(clients)
