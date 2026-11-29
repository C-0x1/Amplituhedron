"""Assistant configuration: provider table, detection, environment overrides, validation and descriptions."""

from __future__ import annotations

import dataclasses
import json

import pytest

from amplituhedron.ai.config import PROVIDERS, WIRES, AIConfig, describe, detect_provider, load_ai_config
from amplituhedron.core.errors import ValidationError

FAKE_OPENAI = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
FAKE_ANTHROPIC = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"
FAKE_XAI = "xai-fakeKEY0123456789abcdefghijklmn"
VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "XAI_API_KEY",
    "AMPLITUHEDRON_AI_PROVIDER",
    "AMPLITUHEDRON_AI_MODEL",
    "AMPLITUHEDRON_AI_WIRE",
    "AMPLITUHEDRON_AI_MAX_TOKENS",
    "AMPLITUHEDRON_AI_BASE_URL",
    "AMPLITUHEDRON_AI_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_provider_table():
    assert set(PROVIDERS) == {"openai", "xai", "anthropic", "openai-compatible", "mock"}
    openai, xai, anthropic = PROVIDERS["openai"], PROVIDERS["xai"], PROVIDERS["anthropic"]
    assert (openai.base_url, openai.key_variable, openai.wire, openai.token_param) == (
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
        "chat",
        "max_completion_tokens",
    )
    assert (xai.base_url, xai.key_variable, xai.wire, xai.token_param) == (
        "https://api.x.ai/v1",
        "XAI_API_KEY",
        "chat",
        "max_completion_tokens",
    )
    assert (anthropic.base_url, anthropic.key_variable, anthropic.wire) == (
        "https://api.anthropic.com",
        "ANTHROPIC_API_KEY",
        "anthropic",
    )
    compatible = PROVIDERS["openai-compatible"]
    assert (compatible.key_variable, compatible.wire, compatible.token_param, compatible.key_required) == (
        "AMPLITUHEDRON_AI_API_KEY",
        "chat",
        "max_tokens",
        False,
    )
    assert PROVIDERS["mock"].wire == "mock" and PROVIDERS["mock"].key_variable is None
    assert all(wire in WIRES for spec in PROVIDERS.values() for wire in spec.wires)


def test_only_an_openai_key_selects_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    assert detect_provider() == "openai"


def test_explicit_provider_wins_over_detected_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_ANTHROPIC)
    assert detect_provider() == "openai"
    monkeypatch.setenv("AMPLITUHEDRON_AI_PROVIDER", "anthropic")
    assert detect_provider() == "anthropic"
    monkeypatch.setenv("AMPLITUHEDRON_AI_PROVIDER", " Mock ")
    assert detect_provider() == "mock"


def test_no_keys_selects_the_mock():
    assert detect_provider() == "mock"
    config = load_ai_config()
    assert (config.provider, config.wire, config.base_url, config.model) == ("mock", "mock", "", "")


def test_detection_order_and_blank_keys(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", FAKE_XAI)
    assert detect_provider() == "xai"
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_ANTHROPIC)
    assert detect_provider() == "anthropic"
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert detect_provider() == "anthropic"


def test_a_base_url_alone_selects_the_compatible_provider(monkeypatch):
    monkeypatch.setenv("AMPLITUHEDRON_AI_BASE_URL", "http://localhost:11434/v1/")
    assert detect_provider() == "openai-compatible"
    config = load_ai_config()
    assert (config.provider, config.wire, config.base_url) == (
        "openai-compatible",
        "chat",
        "http://localhost:11434/v1",
    )


def test_unknown_explicit_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("AMPLITUHEDRON_AI_PROVIDER", "skynet")
    with pytest.raises(ValidationError, match="AMPLITUHEDRON_AI_PROVIDER"):
        detect_provider()
    with pytest.raises(ValidationError, match="unknown provider"):
        load_ai_config(provider="skynet")


def test_defaults_for_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    config = load_ai_config()
    assert config == AIConfig("openai", "", "https://api.openai.com/v1", "chat")
    assert (config.max_tokens, config.temperature, config.timeout) == (4096, None, 120)
    assert (config.budget_usd, config.budget_tokens, config.cache, config.store_transcripts) == (
        None,
        200000,
        True,
        True,
    )


def test_environment_variables_are_read(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    monkeypatch.setenv("AMPLITUHEDRON_AI_MODEL", "gpt-custom")
    monkeypatch.setenv("AMPLITUHEDRON_AI_WIRE", "Responses")
    monkeypatch.setenv("AMPLITUHEDRON_AI_MAX_TOKENS", "777")
    monkeypatch.setenv("AMPLITUHEDRON_AI_BASE_URL", "https://gateway.example.test/openai/v1/")
    config = load_ai_config()
    assert (config.model, config.wire, config.max_tokens, config.base_url) == (
        "gpt-custom",
        "responses",
        777,
        "https://gateway.example.test/openai/v1",
    )


def test_keyword_overrides_beat_the_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    monkeypatch.setenv("AMPLITUHEDRON_AI_MODEL", "from-env")
    monkeypatch.setenv("AMPLITUHEDRON_AI_MAX_TOKENS", "100")
    config = load_ai_config(
        model="from-call", max_tokens=5, temperature=0.3, timeout=9, budget_tokens=None, cache=False
    )
    assert (config.model, config.max_tokens, config.temperature, config.timeout) == ("from-call", 5, 0.3, 9)
    assert config.budget_tokens is None and config.cache is False
    assert load_ai_config(provider="xai").base_url == "https://api.x.ai/v1"


def test_wire_variable_is_ignored_for_single_wire_providers(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_ANTHROPIC)
    monkeypatch.setenv("AMPLITUHEDRON_AI_WIRE", "responses")
    assert load_ai_config().wire == "anthropic"
    assert load_ai_config(provider="mock").wire == "mock"


@pytest.mark.parametrize("value", ["zero", "-5", "0", "12.5"])
def test_invalid_max_tokens_variable_is_rejected(monkeypatch, value):
    monkeypatch.setenv("AMPLITUHEDRON_AI_MAX_TOKENS", value)
    with pytest.raises(ValidationError, match="AMPLITUHEDRON_AI_MAX_TOKENS"):
        load_ai_config()


def test_compatible_provider_needs_a_base_url(monkeypatch):
    monkeypatch.setenv("AMPLITUHEDRON_AI_PROVIDER", "openai-compatible")
    with pytest.raises(ValidationError, match="AMPLITUHEDRON_AI_BASE_URL"):
        load_ai_config()


def test_unknown_override_is_rejected():
    with pytest.raises(ValidationError, match="api_key"):
        load_ai_config(api_key="never accepted here")


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"provider": "skynet"}, "unknown provider"),
        ({"wire": "anthropic"}, "cannot use the wire"),
        ({"wire": "telepathy"}, "cannot use the wire"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": True}, "max_tokens"),
        ({"max_tokens": 10.5}, "max_tokens"),
        ({"temperature": 2.5}, "temperature"),
        ({"temperature": -0.1}, "temperature"),
        ({"timeout": 0}, "timeout"),
        ({"budget_usd": -1}, "budget_usd"),
        ({"budget_tokens": -1}, "budget_tokens"),
        ({"base_url": "ftp://example.test"}, "base_url"),
        ({"base_url": ""}, "base_url"),
    ],
)
def test_config_validation(changes, fragment):
    values = {
        "provider": "openai",
        "model": "m",
        "base_url": "https://api.openai.com/v1",
        "wire": "chat",
    } | changes
    with pytest.raises(ValidationError, match=fragment):
        AIConfig(**values)


def test_config_is_frozen_and_normalises_the_base_url():
    config = AIConfig("openai", "m", "https://api.openai.com/v1///", "responses")
    assert config.base_url == "https://api.openai.com/v1"
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.model = "other"  # type: ignore[misc]
    assert dataclasses.replace(config, model="other").model == "other"


def test_describe_contains_no_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    description = describe(load_ai_config())
    rendered = json.dumps(description)
    assert FAKE_OPENAI not in rendered
    assert FAKE_OPENAI[-4:] not in rendered
    assert description["provider"] == "openai"
    assert description["key_variable"] == "OPENAI_API_KEY"
    assert description["key_set"] is True
    assert description["model"] == "(discovered on first use)"
    assert description["wire"] == "chat"


def test_describe_strips_credentials_from_the_base_url_and_reports_missing_keys():
    config = AIConfig(
        "openai-compatible",
        "local-model",
        f"https://user:{FAKE_XAI}@gateway.example.test:8443/v1?token={FAKE_XAI}",
        "chat",
    )
    description = describe(config)
    assert description["base_url"] == "https://gateway.example.test:8443/v1"
    assert FAKE_XAI not in json.dumps(description)
    assert description["key_set"] is False and description["key_required"] is False
    assert description["model"] == "local-model"
    mock = describe(AIConfig("mock", "mock-1", "", "mock"))
    assert (mock["base_url"], mock["key_variable"], mock["key_set"]) == ("", None, False)
