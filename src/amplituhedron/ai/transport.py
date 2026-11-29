"""HTTP transport for the provider layer, built on the standard library, plus a scripted test double.

:class:`UrllibTransport` is the only place where the laboratory talks to the network. It uses
``urllib.request`` and nothing else, turns every failure into a
:class:`~amplituhedron.ai.messages.ProviderError`, and never logs or echoes request headers.
:class:`FakeTransport` replays a script, so the whole assistant can be tested without a network.

Examples
--------
>>> fake = FakeTransport([("/chat/completions", {"ok": True})])
>>> fake.post_json("https://example.test/v1/chat/completions", {}, {"model": "m"}, 5.0)
{'ok': True}
>>> fake.requests[0]["payload"]
{'model': 'm'}
"""

from __future__ import annotations

import copy
import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.secrets import redact
from amplituhedron.core.errors import ValidationError

__all__ = ["FakeTransport", "Transport", "UrllibTransport"]

_MAX_ERROR_CHARACTERS = 500
_USER_AGENT = "amplituhedron-python"
_NETWORK_ERRORS = (OSError, http.client.HTTPException)


@runtime_checkable
class Transport(Protocol):
    """What the provider layer needs from an HTTP client."""

    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float
    ) -> dict[str, Any]:
        """POST a JSON body and return the decoded JSON object of the answer."""
        ...

    def get_json(self, url: str, headers: Mapping[str, str], timeout: float) -> dict[str, Any]:
        """GET a URL and return the decoded JSON object of the answer."""
        ...

    def post_stream(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float
    ) -> Iterator[str]:
        """POST a JSON body and yield the answer line by line, decoded, without line endings."""
        ...


def _error_message(body: str) -> str:
    """The human-readable message inside a provider's error body."""
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    message: Any = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("type") or error.get("code")
        elif isinstance(error, str):
            message = error
        message = message or data.get("message") or data.get("detail")
    text = message if isinstance(message, str) and message else body.strip()
    text = " ".join(text.split())
    if len(text) > _MAX_ERROR_CHARACTERS:
        text = text[:_MAX_ERROR_CHARACTERS] + "..."
    return redact(text) or "no error message"


def _retry_after(headers: Any) -> float | None:
    value = headers.get("Retry-After") if headers is not None else None
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


class UrllibTransport:
    """HTTP through ``urllib.request``.

    HTTP errors become :class:`ProviderError` with the provider's own message; statuses 408, 409, 429 and
    500 or above are marked retryable, as are network failures and timeouts. Only ``http`` and ``https``
    URLs are accepted. Request headers are used for the request and nothing else; a ``User-Agent`` and,
    for POST requests, a JSON ``Content-Type`` are added when the caller did not set them.

    Parameters
    ----------
    opener
        An ``urllib.request.OpenerDirector`` to use instead of the default one, which honours the system
        proxy settings.
    """

    def __init__(self, opener: urllib.request.OpenerDirector | None = None) -> None:
        self._opener = opener or urllib.request.build_opener()

    def _open(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any] | None, timeout: float
    ) -> Any:
        if not url.lower().startswith(("https://", "http://")):
            raise ValidationError("only http and https URLs can be requested")
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        sent = dict(headers)
        present = {name.lower() for name in sent}
        if "user-agent" not in present:
            sent["User-Agent"] = _USER_AGENT
        if data is not None and "content-type" not in present:
            sent["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url, data=data, headers=sent, method="GET" if data is None else "POST"
        )
        try:
            return self._opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            with exc:
                body = exc.read().decode("utf-8", errors="replace")
                wait = _retry_after(exc.headers)
            raise ProviderError(exc.code, _error_message(body), retry_after=wait) from None
        except _NETWORK_ERRORS as exc:
            reason = getattr(exc, "reason", None) or exc
            raise ProviderError(None, redact(f"network error: {reason}"), retryable=True) from None

    def _json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        try:
            with self._open(url, headers, payload, timeout) as response:
                status = getattr(response, "status", None)
                body = response.read().decode("utf-8", errors="replace")
        except _NETWORK_ERRORS as exc:
            raise ProviderError(None, redact(f"network error: {exc}"), retryable=True) from None
        try:
            data = json.loads(body)
        except ValueError:
            raise ProviderError(status, "the answer was not valid JSON", retryable=False) from None
        if not isinstance(data, dict):
            raise ProviderError(status, "the answer was not a JSON object", retryable=False)
        return data

    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float = 120.0
    ) -> dict[str, Any]:
        """POST ``payload`` as JSON and return the decoded JSON object."""
        return self._json(url, headers, payload, timeout)

    def get_json(self, url: str, headers: Mapping[str, str], timeout: float = 120.0) -> dict[str, Any]:
        """GET ``url`` and return the decoded JSON object."""
        return self._json(url, headers, None, timeout)

    def post_stream(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float = 120.0
    ) -> Iterator[str]:
        """POST ``payload`` and yield the decoded lines of the answer as they arrive."""
        try:
            with self._open(url, headers, payload, timeout) as response:
                for raw in response:
                    yield raw.decode("utf-8", errors="replace").rstrip("\r\n")
        except _NETWORK_ERRORS as exc:
            raise ProviderError(None, redact(f"network error: {exc}"), retryable=True) from None


class FakeTransport:
    """A scripted transport for tests.

    Every request is recorded in :attr:`requests` as a dictionary with the keys ``method``, ``url``,
    ``headers``, ``payload`` and ``timeout``. A request with an exhausted script, an unexpected URL or the
    wrong kind of scripted answer raises :class:`AssertionError`, so a mistake in a test cannot be mistaken
    for a provider failure.

    Parameters
    ----------
    script
        Pairs ``(expected_url_substring, response)`` consumed in order. A dictionary is returned as the
        JSON answer, a list of strings is the line sequence of a streamed answer, and an exception
        instance is raised.
    """

    def __init__(self, script: Sequence[tuple[str, Any]] = ()) -> None:
        self._script: list[tuple[str, Any]] = list(script)
        self.requests: list[dict[str, Any]] = []

    @property
    def remaining(self) -> int:
        """How many scripted answers have not been used yet."""
        return len(self._script)

    def _next(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Any:
        self.requests.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers),
                "payload": copy.deepcopy(dict(payload)) if payload is not None else None,
                "timeout": timeout,
            }
        )
        if not self._script:
            raise AssertionError(f"FakeTransport script exhausted: unexpected {method} {url}")
        expected, answer = self._script.pop(0)
        if expected not in url:
            raise AssertionError(f"FakeTransport expected a URL containing {expected!r}, got {url!r}")
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def _object(self, answer: Any) -> dict[str, Any]:
        if not isinstance(answer, dict):
            raise AssertionError("FakeTransport: a JSON request needs a dictionary in the script")
        return copy.deepcopy(answer)

    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float = 120.0
    ) -> dict[str, Any]:
        """Return the next scripted dictionary, or raise the next scripted exception."""
        return self._object(self._next("POST", url, headers, payload, timeout))

    def get_json(self, url: str, headers: Mapping[str, str], timeout: float = 120.0) -> dict[str, Any]:
        """Return the next scripted dictionary, or raise the next scripted exception."""
        return self._object(self._next("GET", url, headers, None, timeout))

    def post_stream(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float = 120.0
    ) -> Iterator[str]:
        """Yield the next scripted list of lines, or raise the next scripted exception."""
        answer = self._next("POST", url, headers, payload, timeout)
        if isinstance(answer, (str, bytes, dict)) or not isinstance(answer, Sequence):
            raise AssertionError("FakeTransport: a streamed request needs a list of lines in the script")
        return iter([str(line) for line in answer])
