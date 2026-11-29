"""A cache for chat answers, keyed by everything that determines an answer.

:class:`CachedClient` answers an identical request from memory, or from a JSON-lines file, without sending it
again. The key is a SHA-256 digest of the provider, the model, the messages, the tools, the output limit,
the temperature and the continuation, so changing any of them is a miss. Errors are never cached, and a
stored answer is kept without its continuation: a continuation names a server-side response that may no
longer exist, so a later hit simply starts the exchange again from the full history.

A relative cache path is placed under the configured ``data_dir`` in a ``cache`` folder.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> cached = CachedClient(mock_client(script=["first", "second"]))
>>> cached.chat("same"), cached.chat("same"), cached.chat("different")
('first', 'first', 'second')
>>> cached.hits, cached.misses
(1, 2)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from amplituhedron.ai.client import ClientWrapper, SupportsComplete
from amplituhedron.ai.messages import ChatResponse, Message, ToolSpec
from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError

__all__ = ["CachedClient", "cache_key"]

__features__ = ("AI08",)

_CACHE_FOLDER = "cache"


def cache_key(
    provider: str,
    model: str,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    continuation: Mapping[str, Any] | None = None,
) -> str:
    """The SHA-256 digest that identifies one request.

    Examples
    --------
    >>> from amplituhedron.ai.messages import user
    >>> cache_key("p", "m", [user("hi")]) == cache_key("p", "m", [user("hi")])
    True
    >>> cache_key("p", "m", [user("hi")]) == cache_key("p", "other", [user("hi")])
    False
    """
    canonical = {
        "provider": provider,
        "model": model,
        "messages": [message.to_dict() for message in messages],
        "tools": [
            {"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools or ()
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "continuation": dict(continuation) if continuation else None,
    }
    text = json.dumps(canonical, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedClient(ClientWrapper):
    """A client that answers repeated requests from a cache.

    Parameters
    ----------
    client
        The client to ask on a miss.
    path
        An optional JSON-lines file that persists the cache between sessions. A relative path is placed
        under ``<data_dir>/cache``. Without a path the cache lives in memory only.

    Attributes
    ----------
    hits, misses
        How many requests were answered from the cache, and how many were sent to the client.

    Raises
    ------
    ValidationError
        When an existing cache file contains a line that is not a cached answer.
    """

    def __init__(self, client: SupportsComplete, path: str | Path | None = None) -> None:
        super().__init__(client)
        self._entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.path = self._resolve(path)
        if self.path is not None and self.path.is_file():
            self._load(self.path)

    @staticmethod
    def _resolve(path: str | Path | None) -> Path | None:
        if path is None:
            return None
        chosen = Path(path)
        if not chosen.is_absolute():
            chosen = Path(get_config().data_dir) / _CACHE_FOLDER / chosen
        return chosen

    def _load(self, path: Path) -> None:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                self._entries[str(entry["key"])] = dict(entry["response"])
            except (ValueError, KeyError, TypeError):
                raise ValidationError(
                    f"line {number} of the cache file {path.name} is not a cached answer"
                ) from None

    @property
    def size(self) -> int:
        """How many answers are stored."""
        return len(self._entries)

    def _model_in_use(self, overrides: Mapping[str, Any]) -> str:
        if overrides.get("model"):
            return str(overrides["model"])
        resolver = getattr(self.client, "resolved_model", None)
        if callable(resolver):
            return str(resolver())
        return str(getattr(self.client, "model", "") or "")

    def _defaults(self) -> tuple[int | None, float | None]:
        config = getattr(self.client, "config", None)
        return (getattr(config, "max_tokens", None), getattr(config, "temperature", None))

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Answer from the cache when the identical request was answered before; otherwise ask and store."""
        conversation = [Message("user", messages)] if isinstance(messages, str) else list(messages)
        default_tokens, default_temperature = self._defaults()
        max_tokens = overrides.get("max_tokens", default_tokens)
        temperature = overrides.get("temperature", default_temperature)
        key = cache_key(
            str(getattr(self.client, "provider", "")),
            self._model_in_use(overrides),
            conversation,
            tools,
            max_tokens,
            temperature,
            continuation,
        )
        stored = self._entries.get(key)
        if stored is not None:
            self.hits += 1
            return ChatResponse.from_dict(stored)
        self.misses += 1
        response = self.client.complete(conversation, tools, continuation, **overrides)
        record = dataclasses.replace(response, continuation=None).to_dict()
        self._entries[key] = record
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "response": record}, sort_keys=True) + "\n")
        return response

    def clear(self) -> None:
        """Forget every stored answer and reset the counters; a persistent file is emptied too."""
        self._entries.clear()
        self.hits = 0
        self.misses = 0
        if self.path is not None and self.path.is_file():
            self.path.write_text("", encoding="utf-8")
