"""Secret hygiene: reading keys from the environment, loading ``.env`` files and redacting key material.

API keys are read from environment variables only. They are never written to transcripts, caches, logs or
error messages: every piece of text that leaves the provider layer passes through :func:`redact`, which
removes the values of all ``*_API_KEY`` variables that are currently set and anything shaped like a key.

Examples
--------
>>> redact("the key sk-demo0123456789abcdefXYZ was rejected")
'the key *** was rejected'
>>> key_fingerprint("sk-demo0123456789abcdefWXYZ")
'...WXYZ'
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

__all__ = ["KEY_VARIABLES", "get_key", "key_fingerprint", "load_dotenv", "redact", "scrub_headers"]

__features__ = ("AI10",)

KEY_VARIABLES: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "xai": "XAI_API_KEY",
    "openai-compatible": "AMPLITUHEDRON_AI_API_KEY",
}

_MASK = "***"
_KEY_SHAPES = re.compile(r"(?<![A-Za-z0-9])(?:sk-ant-|sk-|xai-)[A-Za-z0-9_\-]{16,}")
_BEARER = re.compile(r"(?i)\b(bearer)\s+(?=[A-Za-z0-9._~+/\-]*\d)[A-Za-z0-9._~+/\-]{8,}=*")
_SENSITIVE_HEADERS = frozenset({"authorization", "proxy-authorization", "x-api-key", "api-key", "cookie"})
_ASSIGNMENT = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_MIN_SECRET_LENGTH = 8


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


def load_dotenv(path: str | os.PathLike[str] = ".env") -> list[str]:
    """Read ``KEY=VALUE`` lines from a file into the environment and return the names that were set.

    Blank lines and lines starting with ``#`` are skipped, an ``export`` prefix is allowed, and matching
    quotes around a value are removed. A variable that already exists is never overridden, and a missing
    file is not an error.
    """
    file = Path(path)
    if not file.is_file():
        return []
    loaded: list[str] = []
    for line in file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(stripped)
        if match is None:
            continue
        name, value = match.group(1), _unquote(match.group(2))
        if name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def _environment_secrets() -> list[str]:
    values = {
        value.strip()
        for name, value in os.environ.items()
        if name.upper().endswith("_API_KEY") and len(value.strip()) >= _MIN_SECRET_LENGTH
    }
    return sorted(values, key=len, reverse=True)


def redact(text: str) -> str:
    """Replace everything that looks like an API key with ``***``.

    Three things are removed: the values of the ``*_API_KEY`` environment variables that are currently
    set, bearer tokens, and strings with the shapes ``sk-...``, ``sk-ant-...`` and ``xai-...``.

    Examples
    --------
    >>> redact('{"Authorization": "Bearer abcdefgh12345678"}')
    '{"Authorization": "Bearer ***"}'
    >>> redact("nothing secret here")
    'nothing secret here'
    """
    if not isinstance(text, str):
        text = str(text)
    for secret in _environment_secrets():
        text = text.replace(secret, _MASK)
    text = _BEARER.sub(lambda match: f"{match.group(1)} {_MASK}", text)
    return _KEY_SHAPES.sub(_MASK, text)


def get_key(provider: str) -> str | None:
    """The API key of ``provider`` from its environment variable, or ``None`` when it is not set."""
    variable = KEY_VARIABLES.get(provider)
    if variable is None:
        return None
    value = os.environ.get(variable, "").strip()
    return value or None


def key_fingerprint(key: str | None) -> str:
    """A label that identifies a key without revealing it: its last four characters only.

    Examples
    --------
    >>> key_fingerprint(None)
    'not set'
    >>> key_fingerprint("short")
    '***'
    """
    if not key:
        return "not set"
    if len(key) < 3 * 4:
        return _MASK
    return f"...{key[-4:]}"


def scrub_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """A copy of ``headers`` that is safe to show: credentials are masked and other values redacted.

    Examples
    --------
    >>> scrub_headers({"x-api-key": "sk-ant-demo0123456789abcdef", "content-type": "application/json"})
    {'x-api-key': '***', 'content-type': 'application/json'}
    """
    return {
        name: _MASK if name.lower() in _SENSITIVE_HEADERS else redact(str(value))
        for name, value in headers.items()
    }
