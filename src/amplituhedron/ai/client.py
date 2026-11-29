"""One chat client for Anthropic, OpenAI, xAI and OpenAI-compatible servers.

:class:`ChatClient` hides the differences between providers: it picks the wire format from the
configuration, adds the right authentication headers, and returns a neutral
:class:`~amplituhedron.ai.messages.ChatResponse`. It also adapts to what a model accepts: when a model is
only served by the Responses API, names its output limit differently or rejects a temperature, the client
adjusts the request once, repeats it, and remembers the adjustment.

Without any configured key the client talks to the deterministic offline mock, so the example runs anywhere.

Examples
--------
>>> from amplituhedron.ai.config import AIConfig
>>> client = ChatClient(AIConfig(provider="mock", model="mock-1", base_url="", wire="mock"))
>>> client.chat("How many cells does the positive Grassmannian Gr+(2,4) have?")
'[mock] How many cells does the positive Grassmannian Gr+(2,4) have?'
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from amplituhedron.ai.config import PROVIDERS, AIConfig, load_ai_config
from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolSpec
from amplituhedron.ai.secrets import get_key
from amplituhedron.ai.transport import Transport, UrllibTransport
from amplituhedron.ai.wire_anthropic import (
    anthropic_headers,
    build_anthropic_request,
    parse_anthropic_response,
)
from amplituhedron.ai.wire_openai_chat import TOKEN_PARAMS, build_chat_request, parse_chat_response
from amplituhedron.ai.wire_openai_responses import build_responses_request, parse_responses_response
from amplituhedron.core.errors import ValidationError

__all__ = ["ChatClient", "ClientWrapper", "Responder", "SupportsComplete", "get_client", "reset_client"]

__features__ = ("AI01",)

_OVERRIDES = frozenset({"model", "max_tokens", "temperature"})
_ADAPTABLE_STATUSES = frozenset({400, 404, 422})
_REJECTION_HINTS = (
    "unsupported",
    "not supported",
    "does not support",
    "unrecognized",
    "unknown",
    "unexpected",
    "extra inputs",
    "not allowed",
    "not permitted",
)
_MAX_ATTEMPTS = 4

_Built = tuple[str, dict[str, Any], Callable[[Mapping[str, Any]], ChatResponse]]


class Responder(Protocol):
    """An offline source of answers for the ``mock`` wire (see :mod:`amplituhedron.ai.mock`)."""

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] | None = None) -> ChatResponse:
        """Answer a conversation without any network access."""
        ...


class SupportsComplete(Protocol):
    """Anything that answers conversations like a :class:`ChatClient`: a client or a wrapper around one."""

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Answer a conversation."""
        ...

    def chat(self, prompt: str, system: str | None = None) -> str:
        """Answer one prompt with text."""
        ...


def _conversation(messages: Sequence[Message] | str) -> list[Message]:
    if isinstance(messages, str):
        return [Message("user", messages)]
    conversation = list(messages)
    if not conversation or not all(isinstance(message, Message) for message in conversation):
        raise ValidationError(
            "messages must be a non-empty sequence of Message objects, or one prompt string"
        )
    return conversation


def _chat(client: SupportsComplete, prompt: str, system: str | None) -> str:
    messages = [Message("system", system)] if system else []
    return client.complete([*messages, Message("user", prompt)]).text


class ChatClient:
    """A chat client for the configured provider.

    Parameters
    ----------
    config
        The configuration; by default it is read from the environment with
        :func:`~amplituhedron.ai.config.load_ai_config`.
    transport
        The HTTP transport; by default :class:`~amplituhedron.ai.transport.UrllibTransport`.
    responder
        The offline answer source of the ``mock`` wire; by default a
        :class:`~amplituhedron.ai.mock.MockProvider` that echoes the prompt.

    Attributes
    ----------
    wire, token_param, model
        The wire format, the name of the output limit and the model currently in use. They start from the
        configuration and are updated when the client adapts to the provider or discovers a model.
    """

    def __init__(
        self,
        config: AIConfig | None = None,
        transport: Transport | None = None,
        responder: Responder | None = None,
    ) -> None:
        self.config = config or load_ai_config()
        if responder is not None and self.config.wire != "mock":
            raise ValidationError("a responder can only be used with the mock wire")
        self.transport: Transport = transport or UrllibTransport()
        self.responder = responder
        self.wire = self.config.wire
        self.model = self.config.model
        self.token_param = PROVIDERS[self.config.provider].token_param
        self._send_temperature = True
        self._adapted: set[str] = set()

    @property
    def provider(self) -> str:
        """The provider name."""
        return self.config.provider

    def __repr__(self) -> str:
        return f"ChatClient(provider={self.provider!r}, model={self.model!r}, wire={self.wire!r})"

    def auth_headers(self) -> dict[str, str]:
        """The request headers, including authentication, for the configured provider.

        Raises
        ------
        ProviderError
            If the provider needs a key and its environment variable is not set.
        """
        if self.wire == "mock":
            return {}
        spec = PROVIDERS[self.provider]
        key = get_key(self.provider)
        if key is None and spec.key_required:
            raise ProviderError(
                None,
                f"no API key found: set the environment variable {spec.key_variable}",
                retryable=False,
                provider=self.provider,
            )
        if self.wire == "anthropic":
            return anthropic_headers(key or "")
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def resolved_model(self) -> str:
        """The model in use; when none is configured it is discovered once and remembered."""
        if not self.model:
            from amplituhedron.ai.models import resolve_model

            self.model = resolve_model(self)
        return self.model

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Send a conversation and return the provider's answer.

        Parameters
        ----------
        messages
            The conversation, or a single prompt string.
        tools
            Tools the model may call.
        continuation
            The ``continuation`` of the previous response of the same exchange, if any. Providers that keep
            state on the server then receive only the new messages.
        **overrides
            ``model``, ``max_tokens`` or ``temperature`` for this request only.

        Raises
        ------
        ProviderError
            If the key is missing, the provider reports an error, or the answer is empty because the
            output limit was reached.
        """
        unknown = sorted(set(overrides) - _OVERRIDES)
        if unknown:
            raise ValidationError(f"unknown override(s) {unknown}; allowed are {sorted(_OVERRIDES)}")
        conversation = _conversation(messages)
        max_tokens = int(overrides.get("max_tokens") or self.config.max_tokens)
        temperature = overrides.get("temperature", self.config.temperature)
        if self.wire == "mock":
            model = overrides.get("model") or self.model or "mock-1"
            response = self._responder().complete(conversation, tools)
        else:
            headers = self.auth_headers()
            model = overrides.get("model") or self.resolved_model()
            response = self._request(
                headers, conversation, tools, continuation, model, max_tokens, temperature
            )
        response = dataclasses.replace(response, provider=self.provider, model=response.model or model)
        if not response.text and not response.tool_calls and response.truncated:
            raise ProviderError(
                None,
                f"the model used all {max_tokens} output tokens before writing an answer (reasoning models "
                "spend output tokens on reasoning); raise max_tokens, for example with the environment "
                "variable AMPLITUHEDRON_AI_MAX_TOKENS",
                retryable=False,
                provider=self.provider,
            )
        return response

    def chat(self, prompt: str, system: str | None = None) -> str:
        """Answer one prompt, optionally under a system instruction, and return the text."""
        return _chat(self, prompt, system)

    def _responder(self) -> Responder:
        if self.responder is None:
            from amplituhedron.ai.mock import MockProvider

            self.responder = MockProvider()
        return self.responder

    def _build(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None,
        continuation: Mapping[str, Any] | None,
        model: str,
        max_tokens: int,
        temperature: float | None,
    ) -> _Built:
        sent = temperature if self._send_temperature else None
        if self.wire == "anthropic":
            path, payload = build_anthropic_request(model, messages, tools, max_tokens, sent)
            return path, payload, parse_anthropic_response
        provider = self.provider
        if self.wire == "responses":
            path, payload = build_responses_request(model, messages, tools, max_tokens, sent, continuation)
            return path, payload, lambda data: parse_responses_response(data, provider)
        path, payload = build_chat_request(model, messages, tools, max_tokens, sent, self.token_param)
        return path, payload, lambda data: parse_chat_response(data, provider)

    def _request(
        self,
        headers: Mapping[str, str],
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None,
        continuation: Mapping[str, Any] | None,
        model: str,
        max_tokens: int,
        temperature: float | None,
    ) -> ChatResponse:
        for attempt in range(_MAX_ATTEMPTS):
            path, payload, parse = self._build(messages, tools, continuation, model, max_tokens, temperature)
            try:
                data = self.transport.post_json(
                    self.config.base_url + path, headers, payload, self.config.timeout
                )
            except ProviderError as exc:
                if attempt + 1 < _MAX_ATTEMPTS and self._adapt(exc, "temperature" in payload):
                    continue
                raise self._labelled(exc) from None
            return parse(data)
        raise AssertionError("unreachable")  # pragma: no cover

    def _adapt(self, error: ProviderError, sent_temperature: bool) -> bool:
        """Adjust the request after a rejection; return whether a different request is worth sending."""
        if error.status not in _ADAPTABLE_STATUSES:
            return False
        text = error.message.lower()
        if self.wire == "chat" and "responses" in text and "wire" not in self._adapted:
            self._adapted.add("wire")
            self.wire = "responses"
            return True
        rejected = any(hint in text for hint in _REJECTION_HINTS)
        names_limit = any(name in text for name in TOKEN_PARAMS)
        if self.wire == "chat" and rejected and names_limit and "token_param" not in self._adapted:
            self._adapted.add("token_param")
            self.token_param = next(name for name in TOKEN_PARAMS if name != self.token_param)
            return True
        if sent_temperature and rejected and "temperature" in text and "temperature" not in self._adapted:
            self._adapted.add("temperature")
            self._send_temperature = False
            return True
        return False

    def _labelled(self, error: ProviderError) -> ProviderError:
        """The same error with the provider name, and a hint for rejected keys."""
        message = error.message
        variable = PROVIDERS[self.provider].key_variable
        if error.status in (401, 403) and variable:
            message = f"{message} (check the key in the environment variable {variable})"
        return ProviderError(error.status, message, error.retryable, self.provider, error.retry_after)


class ClientWrapper:
    """Base class for clients that add behaviour around another client.

    Subclasses override :meth:`complete`; every other attribute (``config``, ``provider``, ``model`` and so
    on) is taken from the wrapped client, so wrappers can be stacked in any order.
    """

    def __init__(self, client: SupportsComplete) -> None:
        self.client = client

    def __getattr__(self, name: str) -> Any:
        if name == "client":
            raise AttributeError(name)
        return getattr(self.client, name)

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Forward to the wrapped client."""
        return self.client.complete(messages, tools, continuation, **overrides)

    def chat(self, prompt: str, system: str | None = None) -> str:
        """Answer one prompt, optionally under a system instruction, and return the text."""
        return _chat(self, prompt, system)


_default: ChatClient | None = None


def get_client() -> ChatClient:
    """The shared default client, built from the environment on first use."""
    global _default
    if _default is None:
        _default = ChatClient()
    return _default


def reset_client() -> None:
    """Forget the shared default client, so the next :func:`get_client` reads the environment again."""
    global _default
    _default = None
