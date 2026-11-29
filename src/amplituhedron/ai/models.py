"""Model discovery: list what a provider offers and choose a sensible default.

Model names change often, so none is hard-wired into the client. :func:`resolve_model` uses the configured
model when there is one; otherwise it asks the provider for its model list and picks the first entry of
:data:`PREFERENCES` that is available. The preference lists are editable defaults and may be outdated;
set ``AMPLITUHEDRON_AI_MODEL`` to choose a model explicitly.

Examples
--------
>>> from amplituhedron.ai.client import ChatClient
>>> from amplituhedron.ai.config import AIConfig
>>> client = ChatClient(AIConfig(provider="mock", model="", base_url="", wire="mock"))
>>> list_models(client), resolve_model(client)
(['mock-1'], 'mock-1')
"""

from __future__ import annotations

from typing import Any

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.messages import ProviderError

__all__ = [
    "MOCK_MODEL",
    "PREFERENCES",
    "PREFIXES",
    "clear_model_cache",
    "list_models",
    "model_table",
    "resolve_model",
]

__features__ = ("AI03",)

MOCK_MODEL = "mock-1"

PREFERENCES: dict[str, list[str]] = {
    "openai": ["gpt-6-luna", "gpt-6.1-terra", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-6.2-sol"],
    "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
    "xai": ["grok-4.7"],
}

PREFIXES: dict[str, str] = {"openai": "gpt-", "anthropic": "claude-", "xai": "grok-"}

_RESOLVED: dict[tuple[str, str], str] = {}


def clear_model_cache() -> None:
    """Forget every model chosen by :func:`resolve_model`."""
    _RESOLVED.clear()


def list_models(client: ChatClient) -> list[str]:
    """The model identifiers the provider offers, in the provider's order.

    OpenAI-style providers are asked at ``{base}/models`` and Anthropic at ``{base}/v1/models``; the
    identifiers are the ``id`` fields of the ``data`` array. The mock provider offers one model.

    Raises
    ------
    ProviderError
        If the key is missing or the provider cannot be reached.
    """
    config = client.config
    if config.wire == "mock":
        return [MOCK_MODEL]
    path = "/v1/models" if config.wire == "anthropic" else "/models"
    try:
        data = client.transport.get_json(config.base_url + path, client.auth_headers(), config.timeout)
    except ProviderError as exc:
        raise ProviderError(
            exc.status, exc.message, exc.retryable, config.provider, exc.retry_after
        ) from None
    entries: Any = data.get("data")
    if not isinstance(entries, list):
        return []
    return [str(entry["id"]) for entry in entries if isinstance(entry, dict) and entry.get("id")]


def _choose(provider: str, available: list[str]) -> str | None:
    for preferred in PREFERENCES.get(provider, []):
        if preferred in available:
            return preferred
    prefix = PREFIXES.get(provider)
    if prefix is None:
        return available[0] if available else None
    return next((model for model in available if model.startswith(prefix)), None)


def resolve_model(client: ChatClient) -> str:
    """The model the client should use.

    In order: the configured model; the first entry of :data:`PREFERENCES` that the provider lists; the
    first listed model with the provider's prefix (``gpt-``, ``claude-``, ``grok-``); and, when the list
    cannot be fetched or contains nothing suitable, the first preference. A choice made from a fetched list
    is cached per provider and base URL.

    Raises
    ------
    ProviderError
        If no model is configured and none can be chosen, which only happens for OpenAI-compatible
        servers that do not list their models.
    """
    config = client.config
    if config.model:
        return config.model
    if config.wire == "mock":
        return MOCK_MODEL
    key = (config.provider, config.base_url)
    if key in _RESOLVED:
        return _RESOLVED[key]
    try:
        available = list_models(client)
    except ProviderError:
        available = None
    chosen = _choose(config.provider, available) if available else None
    if chosen is not None:
        _RESOLVED[key] = chosen
        return chosen
    preferences = PREFERENCES.get(config.provider, [])
    if not preferences:
        raise ProviderError(
            None,
            "no model is configured and the server does not list any; set AMPLITUHEDRON_AI_MODEL",
            retryable=False,
            provider=config.provider,
        )
    return preferences[0]


def model_table(client: ChatClient) -> list[dict[str, Any]]:
    """One row per listed model: its name, its rank in the preference list, and whether it is selected.

    Rows are ordered with the preferred models first. When the list cannot be fetched the table holds the
    preference list itself, marked as not confirmed by the provider.
    """
    provider = client.config.provider
    preferences = [MOCK_MODEL] if client.config.wire == "mock" else PREFERENCES.get(provider, [])
    try:
        available = list_models(client)
        listed = True
    except ProviderError:
        available = list(preferences)
        listed = False
    selected = resolve_model(client) if (available or client.config.model) else None
    rank = {model: position + 1 for position, model in enumerate(preferences)}
    ordered = sorted(available, key=lambda model: (rank.get(model, len(rank) + 1), available.index(model)))
    return [
        {"model": model, "preference": rank.get(model), "selected": model == selected, "listed": listed}
        for model in ordered
    ]
