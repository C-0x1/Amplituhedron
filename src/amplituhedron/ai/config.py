"""Assistant configuration: the provider table, automatic provider detection and safe descriptions.

The assistant is configured through environment variables, so no key ever has to appear in a notebook:

``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ``XAI_API_KEY``
    The key of the corresponding provider.
``AMPLITUHEDRON_AI_PROVIDER``
    Force a provider: ``openai``, ``anthropic``, ``xai``, ``openai-compatible`` or ``mock``.
``AMPLITUHEDRON_AI_MODEL``
    The model name. Without it the best available model is discovered.
``AMPLITUHEDRON_AI_WIRE``
    The wire format for OpenAI-style providers: ``chat`` or ``responses``.
``AMPLITUHEDRON_AI_MAX_TOKENS``
    The output token limit of one request.
``AMPLITUHEDRON_AI_BASE_URL``
    The base URL of an OpenAI-compatible server, or of a gateway in front of a provider.
``AMPLITUHEDRON_AI_API_KEY``
    An optional key for the OpenAI-compatible server.

Without any key the provider is ``mock``, a deterministic offline stand-in, so every notebook and test
runs without a network.

Examples
--------
>>> config = AIConfig(provider="mock", model="mock-1", base_url="", wire="mock")
>>> describe(config)["provider"], describe(config)["key_set"]
('mock', False)
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from amplituhedron.ai.secrets import KEY_VARIABLES, get_key, redact
from amplituhedron.core.errors import ValidationError

__all__ = ["PROVIDERS", "WIRES", "AIConfig", "ProviderSpec", "describe", "detect_provider", "load_ai_config"]

__features__ = ("AI02",)

WIRES = ("chat", "responses", "anthropic", "mock")
_OPENAI_STYLE = ("chat", "responses")
_DETECTION_ORDER = ("openai", "anthropic", "xai")


@dataclass(frozen=True)
class ProviderSpec:
    """One row of the provider table.

    ``wires`` lists the wire formats the provider accepts, the default one first. ``token_param`` is the
    name of the output limit in Chat Completions requests.
    """

    name: str
    base_url: str
    key_variable: str | None
    wires: tuple[str, ...]
    token_param: str = "max_completion_tokens"
    key_required: bool = True

    @property
    def wire(self) -> str:
        """The default wire format."""
        return self.wires[0]


PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec("openai", "https://api.openai.com/v1", KEY_VARIABLES["openai"], _OPENAI_STYLE),
    "xai": ProviderSpec("xai", "https://api.x.ai/v1", KEY_VARIABLES["xai"], _OPENAI_STYLE),
    "anthropic": ProviderSpec(
        "anthropic", "https://api.anthropic.com", KEY_VARIABLES["anthropic"], ("anthropic",)
    ),
    "openai-compatible": ProviderSpec(
        "openai-compatible",
        "",
        KEY_VARIABLES["openai-compatible"],
        _OPENAI_STYLE,
        "max_tokens",
        key_required=False,
    ),
    "mock": ProviderSpec("mock", "", None, ("mock",), key_required=False),
}


@dataclass(frozen=True)
class AIConfig:
    """Everything the assistant needs to know about its provider, except the key.

    An empty ``model`` means "discover the best available model on first use". ``budget_tokens`` and
    ``budget_usd`` bound what one session may spend; ``None`` removes the bound.
    """

    provider: str
    model: str
    base_url: str
    wire: str
    max_tokens: int = 4096
    temperature: float | None = None
    timeout: float = 120
    budget_usd: float | None = None
    budget_tokens: int | None = 200000
    cache: bool = True
    store_transcripts: bool = True

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValidationError(f"unknown provider {self.provider!r}; choose one of {sorted(PROVIDERS)}")
        allowed = PROVIDERS[self.provider].wires
        if self.wire not in allowed:
            raise ValidationError(
                f"the provider {self.provider!r} cannot use the wire {self.wire!r}; use {list(allowed)}"
            )
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValidationError("max_tokens must be a positive integer")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValidationError("temperature must lie between 0 and 2")
        if self.timeout <= 0:
            raise ValidationError("timeout must be positive")
        if self.budget_usd is not None and self.budget_usd < 0:
            raise ValidationError("budget_usd must not be negative")
        if self.budget_tokens is not None and self.budget_tokens < 0:
            raise ValidationError("budget_tokens must not be negative")
        if self.wire != "mock" and not self.base_url.lower().startswith(("https://", "http://")):
            raise ValidationError(f"base_url must be an http or https URL, got {self.base_url!r}")
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def detect_provider() -> str:
    """Choose the provider from the environment.

    ``AMPLITUHEDRON_AI_PROVIDER`` wins when it is set. Otherwise the first of openai, anthropic and xai
    whose key is set is used; then ``openai-compatible`` if ``AMPLITUHEDRON_AI_BASE_URL`` is set; and
    ``mock`` when nothing is configured.

    Raises
    ------
    ValidationError
        If ``AMPLITUHEDRON_AI_PROVIDER`` names an unknown provider.
    """
    explicit = _env("AMPLITUHEDRON_AI_PROVIDER").lower()
    if explicit:
        if explicit not in PROVIDERS:
            raise ValidationError(
                f"AMPLITUHEDRON_AI_PROVIDER is {explicit!r}; it must be one of {sorted(PROVIDERS)}"
            )
        return explicit
    for provider in _DETECTION_ORDER:
        if get_key(provider):
            return provider
    if _env("AMPLITUHEDRON_AI_BASE_URL"):
        return "openai-compatible"
    return "mock"


def load_ai_config(**overrides: Any) -> AIConfig:
    """Build the configuration from the environment; keyword arguments override individual fields.

    Examples
    --------
    >>> load_ai_config(provider="mock").wire
    'mock'

    Raises
    ------
    ValidationError
        If an override is not a field of :class:`AIConfig`, a variable holds an invalid value, or the
        OpenAI-compatible provider is selected without a base URL.
    """
    known = {f.name for f in dataclasses.fields(AIConfig)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValidationError(f"unknown configuration field(s) {unknown}; the fields are {sorted(known)}")
    provider = overrides.pop("provider", None) or detect_provider()
    if provider not in PROVIDERS:
        raise ValidationError(f"unknown provider {provider!r}; choose one of {sorted(PROVIDERS)}")
    spec = PROVIDERS[provider]
    values: dict[str, Any] = {
        "provider": provider,
        "model": _env("AMPLITUHEDRON_AI_MODEL"),
        "wire": spec.wire,
    }
    if provider == "mock":
        values["base_url"] = ""
    else:
        values["base_url"] = _env("AMPLITUHEDRON_AI_BASE_URL") or spec.base_url
        if not values["base_url"]:
            raise ValidationError(
                "the openai-compatible provider needs the server address in AMPLITUHEDRON_AI_BASE_URL"
            )
        wire = _env("AMPLITUHEDRON_AI_WIRE").lower()
        if wire and len(spec.wires) > 1:
            values["wire"] = wire
    limit = _env("AMPLITUHEDRON_AI_MAX_TOKENS")
    if limit:
        if not limit.isdigit() or int(limit) < 1:
            raise ValidationError(f"AMPLITUHEDRON_AI_MAX_TOKENS must be a positive integer, got {limit!r}")
        values["max_tokens"] = int(limit)
    values.update(overrides)
    return AIConfig(**values)


def _without_credentials(url: str) -> str:
    """The URL without user name, password, query or fragment, which may all carry secrets."""
    if not url:
        return ""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return redact(urlunsplit((parts.scheme, host, parts.path, "", "")))


def describe(config: AIConfig) -> dict[str, Any]:
    """A dictionary describing ``config`` that is safe to print, log or store.

    It says which environment variable holds the key and whether it is set, and never contains key
    material: not the key, not a part of it, and no credentials embedded in the base URL.
    """
    spec = PROVIDERS[config.provider]
    return {
        "provider": config.provider,
        "model": config.model or "(discovered on first use)",
        "base_url": _without_credentials(config.base_url),
        "wire": config.wire,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "timeout": config.timeout,
        "budget_usd": config.budget_usd,
        "budget_tokens": config.budget_tokens,
        "cache": config.cache,
        "store_transcripts": config.store_transcripts,
        "key_variable": spec.key_variable,
        "key_set": get_key(config.provider) is not None,
        "key_required": spec.key_required,
    }
