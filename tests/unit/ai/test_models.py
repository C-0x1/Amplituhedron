"""Model discovery: listing per provider, preference order, fallbacks, caching and the model table."""

from __future__ import annotations

import pytest

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.config import AIConfig, load_ai_config
from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.models import (
    MOCK_MODEL,
    PREFERENCES,
    PREFIXES,
    clear_model_cache,
    list_models,
    model_table,
    resolve_model,
)
from amplituhedron.ai.transport import FakeTransport

OPENAI_KEY = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
ANTHROPIC_KEY = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"


def listing(*names):
    return {"object": "list", "data": [{"id": name, "object": "model"} for name in names]}


def openai_client(script, monkeypatch, model=""):
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    transport = FakeTransport(script)
    return ChatClient(load_ai_config(model=model), transport), transport


def test_preference_table():
    assert PREFERENCES == {
        "openai": ["gpt-6-luna", "gpt-6.1-terra", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-6.2-sol"],
        "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
        "xai": ["grok-4.7"],
    }
    assert PREFIXES == {"openai": "gpt-", "anthropic": "claude-", "xai": "grok-"}


def test_list_models_for_openai_style_providers(monkeypatch):
    client, transport = openai_client([("/models", listing("gpt-a", "gpt-b"))], monkeypatch)
    assert list_models(client) == ["gpt-a", "gpt-b"]
    request = transport.requests[0]
    assert (request["method"], request["url"]) == ("GET", "https://api.openai.com/v1/models")
    assert request["headers"]["Authorization"] == f"Bearer {OPENAI_KEY}"


def test_list_models_for_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    transport = FakeTransport([("/v1/models", listing("claude-a"))])
    client = ChatClient(load_ai_config(), transport)
    assert list_models(client) == ["claude-a"]
    request = transport.requests[0]
    assert request["url"] == "https://api.anthropic.com/v1/models"
    assert request["headers"]["x-api-key"] == ANTHROPIC_KEY
    assert request["headers"]["anthropic-version"] == "2023-06-01"


def test_list_models_tolerates_odd_payloads_and_labels_errors(monkeypatch):
    client, _ = openai_client(
        [
            ("/models", {"data": None}),
            ("/models", {"data": [{"id": "gpt-a"}, {"name": "no id"}, "junk"]}),
            ("/models", ProviderError(503, "down")),
        ],
        monkeypatch,
    )
    assert list_models(client) == []
    assert list_models(client) == ["gpt-a"]
    with pytest.raises(ProviderError) as caught:
        list_models(client)
    assert (caught.value.provider, caught.value.status, caught.value.retryable) == ("openai", 503, True)


def test_resolve_picks_the_first_available_preference(monkeypatch):
    client, _ = openai_client(
        [("/models", listing("gpt-6.2-sol", "gpt-5.4-mini", "gpt-6.1-terra", "text-embedding-test"))],
        monkeypatch,
    )
    assert resolve_model(client) == "gpt-6.1-terra"


def test_resolve_prefers_the_top_preference_when_listed(monkeypatch):
    client, _ = openai_client([("/models", listing("gpt-6.1-terra", "gpt-6-luna"))], monkeypatch)
    assert resolve_model(client) == "gpt-6-luna"


def test_resolve_falls_back_to_the_first_preference_when_listing_raises(monkeypatch):
    client, transport = openai_client(
        [("/models", ProviderError(500, "server error")), ("/models", listing("gpt-5.4-mini"))], monkeypatch
    )
    assert resolve_model(client) == "gpt-6-luna"
    assert resolve_model(client) == "gpt-5.4-mini"
    assert len(transport.requests) == 2


def test_resolve_uses_the_provider_prefix_when_no_preference_is_listed(monkeypatch):
    client, _ = openai_client(
        [("/models", listing("text-embedding-test", "gpt-9-nova", "gpt-9-nova-mini"))], monkeypatch
    )
    assert resolve_model(client) == "gpt-9-nova"


def test_resolve_falls_back_to_the_first_preference_when_nothing_suitable_is_listed(monkeypatch):
    client, _ = openai_client([("/models", listing("text-embedding-test", "image-model"))], monkeypatch)
    assert resolve_model(client) == "gpt-6-luna"


def test_configured_model_wins_without_any_request(monkeypatch):
    client, transport = openai_client([], monkeypatch, model="my-fine-tune")
    assert resolve_model(client) == "my-fine-tune"
    assert transport.requests == []


def test_a_choice_from_a_listing_is_cached_per_provider(monkeypatch):
    client, transport = openai_client([("/models", listing("gpt-5.6-luna"))], monkeypatch)
    assert resolve_model(client) == "gpt-5.6-luna"
    other, other_transport = openai_client([], monkeypatch)
    assert resolve_model(other) == "gpt-5.6-luna"
    assert len(transport.requests) == 1 and other_transport.requests == []
    clear_model_cache()
    refreshed, _ = openai_client([("/models", listing("gpt-6-luna"))], monkeypatch)
    assert resolve_model(refreshed) == "gpt-6-luna"


def test_anthropic_resolution(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    transport = FakeTransport([("/v1/models", listing("claude-opus-5-5", "claude-sonnet-5-5"))])
    assert resolve_model(ChatClient(load_ai_config(), transport)) == "claude-sonnet-5-5"


def test_compatible_server_uses_its_first_model_or_asks_for_one(monkeypatch):
    monkeypatch.setenv("AMPLITUHEDRON_AI_BASE_URL", "http://localhost:11434/v1")
    transport = FakeTransport([("/models", listing("llama-local", "other-local"))])
    assert resolve_model(ChatClient(load_ai_config(), transport)) == "llama-local"
    clear_model_cache()
    silent = FakeTransport([("/models", ProviderError(404, "not found"))])
    with pytest.raises(ProviderError, match="AMPLITUHEDRON_AI_MODEL"):
        resolve_model(ChatClient(load_ai_config(), silent))


def test_mock_provider_has_one_model():
    client = ChatClient(AIConfig("mock", "", "", "mock"))
    assert list_models(client) == [MOCK_MODEL] == ["mock-1"]
    assert resolve_model(client) == "mock-1"
    assert model_table(client) == [{"model": "mock-1", "preference": 1, "selected": True, "listed": True}]


def test_model_table_orders_preferences_first_and_marks_the_selection(monkeypatch):
    names = ("text-embedding-test", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-zeta")
    client, _ = openai_client([("/models", listing(*names)), ("/models", listing(*names))], monkeypatch)
    table = model_table(client)
    assert [row["model"] for row in table] == [
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "text-embedding-test",
        "gpt-zeta",
    ]
    assert [row["preference"] for row in table] == [2, 5, None, None]
    assert [row["selected"] for row in table] == [True, False, False, False]
    assert all(row["listed"] for row in table)


def test_model_table_without_a_listing_shows_unconfirmed_preferences(monkeypatch):
    client, _ = openai_client(
        [("/models", ProviderError(500, "down")), ("/models", ProviderError(500, "down"))], monkeypatch
    )
    table = model_table(client)
    assert [row["model"] for row in table] == PREFERENCES["openai"]
    assert table[0]["selected"] is True
    assert not any(row["listed"] for row in table)
