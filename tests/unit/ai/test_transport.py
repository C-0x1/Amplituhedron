"""Transports: the scripted fake, and the urllib transport against a local HTTP server."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.transport import FakeTransport, Transport, UrllibTransport
from amplituhedron.core.errors import ValidationError

SECRET = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"


def test_fake_transport_returns_scripted_responses_in_order_and_records_requests():
    fake = FakeTransport(
        [("/chat/completions", {"n": 1}), ("/models", {"n": 2}), ("/chat/completions", {"n": 3})]
    )
    assert fake.post_json(
        "https://api.test/v1/chat/completions", {"Authorization": "Bearer k"}, {"model": "m"}, 7.0
    ) == {"n": 1}
    assert fake.get_json("https://api.test/v1/models", {"h": "v"}, 3.0) == {"n": 2}
    assert fake.post_json("https://api.test/v1/chat/completions", {}, {"model": "other"}) == {"n": 3}
    assert fake.remaining == 0
    assert [r["method"] for r in fake.requests] == ["POST", "GET", "POST"]
    assert fake.requests[0] == {
        "method": "POST",
        "url": "https://api.test/v1/chat/completions",
        "headers": {"Authorization": "Bearer k"},
        "payload": {"model": "m"},
        "timeout": 7.0,
    }
    assert fake.requests[1]["payload"] is None
    assert fake.requests[2]["payload"] == {"model": "other"}


def test_fake_transport_raises_when_the_script_is_exhausted():
    fake = FakeTransport([("/a", {})])
    fake.post_json("https://api.test/a", {}, {})
    with pytest.raises(AssertionError, match="exhausted"):
        fake.post_json("https://api.test/a", {}, {})
    assert len(fake.requests) == 2


def test_fake_transport_raises_when_the_url_does_not_match():
    fake = FakeTransport([("/responses", {})])
    with pytest.raises(AssertionError, match="/responses"):
        fake.post_json("https://api.test/v1/chat/completions", {}, {})


def test_fake_transport_raises_scripted_exceptions_and_429_is_retryable():
    fake = FakeTransport([("/chat", ProviderError(429, "rate limited")), ("/chat", {"ok": True})])
    with pytest.raises(ProviderError) as caught:
        fake.post_json("https://api.test/chat", {}, {})
    assert caught.value.status == 429
    assert caught.value.retryable is True
    assert fake.post_json("https://api.test/chat", {}, {}) == {"ok": True}


def test_fake_transport_copies_payloads_and_answers():
    answer = {"choices": [{"index": 0}]}
    fake = FakeTransport([("/a", answer), ("/a", answer)])
    payload = {"messages": [{"role": "user", "content": "x"}]}
    first = fake.post_json("https://api.test/a", {}, payload)
    payload["messages"].append({"role": "user", "content": "later"})
    first["choices"].append("mutated")
    assert fake.requests[0]["payload"] == {"messages": [{"role": "user", "content": "x"}]}
    assert answer == {"choices": [{"index": 0}]}


def test_fake_transport_streams_lines_and_checks_the_kind_of_answer():
    fake = FakeTransport(
        [("/s", ["data: 1", "", "data: [DONE]"]), ("/s", {"not": "lines"}), ("/j", ["lines"])]
    )
    assert list(fake.post_stream("https://api.test/s", {}, {"stream": True})) == [
        "data: 1",
        "",
        "data: [DONE]",
    ]
    with pytest.raises(AssertionError, match="list of lines"):
        fake.post_stream("https://api.test/s", {}, {})
    with pytest.raises(AssertionError, match="dictionary"):
        fake.post_json("https://api.test/j", {}, {})


def test_both_transports_satisfy_the_protocol():
    assert isinstance(FakeTransport(), Transport)
    assert isinstance(UrllibTransport(), Transport)


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, *args):
        return None

    def _send(self, status, body, content_type="application/json", extra=()):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        type(self).seen.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
        if self.path == "/v1/models":
            self._send(200, {"data": [{"id": "model-a"}, {"id": "model-b"}]})
        else:
            self._send(404, {"error": {"message": "unknown path", "type": "not_found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).seen.append(
            {"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body}
        )
        if self.path == "/v1/echo":
            self._send(200, {"echo": body})
        elif self.path == "/v1/limited":
            self._send(429, {"error": {"message": "slow down"}}, extra=[("Retry-After", "3")])
        elif self.path == "/v1/anthropic-error":
            self._send(
                400,
                {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "max_tokens is required"},
                },
            )
        elif self.path == "/v1/string-error":
            self._send(409, {"error": "conflict while saving"})
        elif self.path == "/v1/leaky":
            self._send(401, {"error": {"message": f"Incorrect API key provided: {SECRET}"}})
        elif self.path == "/v1/long":
            self._send(400, {"error": {"message": "word " * 400}}, extra=[("Retry-After", "soon")])
        elif self.path == "/v1/coded":
            self._send(400, {"error": {"code": "model_not_found"}}, extra=[("Retry-After", "-3")])
        elif self.path == "/v1/empty":
            self._send(502, b"")
        elif self.path == "/v1/crash":
            self._send(503, b"<html>upstream   unavailable</html>", "text/html")
        elif self.path == "/v1/not-json":
            self._send(200, b"plain text", "text/plain")
        elif self.path == "/v1/array":
            self._send(200, [1, 2, 3])
        elif self.path == "/v1/stream":
            self._send(200, b'data: {"n": 1}\r\n\r\ndata: {"n": 2}\n\ndata: [DONE]\n', "text/event-stream")
        else:
            self._send(404, {"message": "no such route"})


@pytest.fixture
def server():
    _Handler.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def transport():
    return UrllibTransport(urllib.request.build_opener(urllib.request.ProxyHandler({})))


def test_urllib_post_json_sends_the_body_and_headers(server, transport):
    answer = transport.post_json(
        f"{server}/v1/echo",
        {"Authorization": f"Bearer {SECRET}", "Content-Type": "application/json"},
        {"model": "m", "n": 2},
        10.0,
    )
    assert answer == {"echo": {"model": "m", "n": 2}}
    request = _Handler.seen[-1]
    assert request["method"] == "POST"
    assert request["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert request["headers"]["Content-Type"] == "application/json"


def test_urllib_adds_default_user_agent_and_content_type_only_when_missing(server, transport):
    transport.post_json(f"{server}/v1/echo", {}, {"a": 1}, 10.0)
    headers = _Handler.seen[-1]["headers"]
    assert headers["User-Agent"] == "amplituhedron-python"
    assert headers["Content-Type"] == "application/json"
    transport.post_json(
        f"{server}/v1/echo",
        {"user-agent": "custom/1.0", "content-type": "application/json; charset=utf-8"},
        {"a": 1},
        10.0,
    )
    headers = _Handler.seen[-1]["headers"]
    assert headers["User-Agent"] == "custom/1.0"
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    transport.get_json(f"{server}/v1/models", {}, 10.0)
    assert "Content-Type" not in _Handler.seen[-1]["headers"]


def test_urllib_get_json(server, transport):
    assert transport.get_json(f"{server}/v1/models", {"x-api-key": "k"}, 10.0) == {
        "data": [{"id": "model-a"}, {"id": "model-b"}]
    }
    assert _Handler.seen[-1]["method"] == "GET"


@pytest.mark.parametrize(
    ("path", "status", "retryable", "fragment"),
    [
        ("/v1/limited", 429, True, "slow down"),
        ("/v1/anthropic-error", 400, False, "max_tokens is required"),
        ("/v1/string-error", 409, True, "conflict while saving"),
        ("/v1/crash", 503, True, "<html>upstream unavailable</html>"),
        ("/v1/missing", 404, False, "no such route"),
    ],
)
def test_urllib_http_errors_become_provider_errors(server, transport, path, status, retryable, fragment):
    with pytest.raises(ProviderError) as caught:
        transport.post_json(f"{server}{path}", {"Authorization": f"Bearer {SECRET}"}, {"model": "m"}, 10.0)
    error = caught.value
    assert error.status == status
    assert error.retryable is retryable
    assert fragment in error.message
    assert SECRET not in repr(error) and SECRET not in str(error)
    assert error.__cause__ is None and error.__suppress_context__ is True


def test_urllib_reads_retry_after(server, transport):
    with pytest.raises(ProviderError) as caught:
        transport.post_json(f"{server}/v1/limited", {}, {}, 10.0)
    assert caught.value.retry_after == 3.0


def test_urllib_redacts_keys_echoed_by_the_server(server, transport):
    with pytest.raises(ProviderError) as caught:
        transport.post_json(f"{server}/v1/leaky", {}, {}, 10.0)
    assert caught.value.status == 401
    assert SECRET not in caught.value.message
    assert "Incorrect API key provided: ***" in caught.value.message


def test_urllib_rejects_answers_that_are_not_json_objects(server, transport):
    with pytest.raises(ProviderError, match="not valid JSON") as caught:
        transport.post_json(f"{server}/v1/not-json", {}, {}, 10.0)
    assert caught.value.retryable is False
    with pytest.raises(ProviderError, match="not a JSON object"):
        transport.post_json(f"{server}/v1/array", {}, {}, 10.0)


def test_urllib_post_stream_yields_decoded_lines(server, transport):
    lines = list(transport.post_stream(f"{server}/v1/stream", {}, {"stream": True}, 10.0))
    assert lines == ['data: {"n": 1}', "", 'data: {"n": 2}', "", "data: [DONE]"]


def test_urllib_stream_errors_surface_on_first_use(server, transport):
    stream = transport.post_stream(f"{server}/v1/limited", {}, {}, 10.0)
    with pytest.raises(ProviderError) as caught:
        next(stream)
    assert caught.value.status == 429


def test_urllib_network_failure_is_retryable(transport):
    closed = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = closed.server_address[1]
    closed.server_close()
    with pytest.raises(ProviderError) as caught:
        transport.post_json(
            f"http://127.0.0.1:{port}/v1/echo", {"Authorization": f"Bearer {SECRET}"}, {}, 5.0
        )
    assert caught.value.status is None
    assert caught.value.retryable is True
    assert "network error" in caught.value.message
    assert SECRET not in repr(caught.value)


@pytest.mark.parametrize("url", ["file:///etc/hostname", "ftp://example.test/x", "example.test/v1"])
def test_urllib_only_requests_http_and_https(transport, url):
    with pytest.raises(ValidationError, match="http"):
        transport.get_json(url, {}, 5.0)
    with pytest.raises(ValidationError, match="http"):
        next(transport.post_stream(url, {}, {}, 5.0))


def test_urllib_truncates_long_messages_and_ignores_unusable_retry_delays(server, transport):
    with pytest.raises(ProviderError) as caught:
        transport.post_json(f"{server}/v1/long", {}, {}, 10.0)
    assert len(caught.value.message) == 503 and caught.value.message.endswith("...")
    assert caught.value.retry_after is None
    with pytest.raises(ProviderError) as caught:
        transport.post_json(f"{server}/v1/coded", {}, {}, 10.0)
    assert caught.value.message == "model_not_found"
    assert caught.value.retry_after is None
    with pytest.raises(ProviderError) as caught:
        transport.post_json(f"{server}/v1/empty", {}, {}, 10.0)
    assert (caught.value.status, caught.value.message, caught.value.retryable) == (
        502,
        "no error message",
        True,
    )


class _BrokenResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self):
        raise ConnectionResetError("connection reset by peer")

    def __iter__(self):
        raise TimeoutError("timed out")


class _BrokenOpener:
    def open(self, request, timeout):
        return _BrokenResponse()


def test_failures_while_reading_the_answer_are_retryable_provider_errors():
    broken = UrllibTransport(_BrokenOpener())  # type: ignore[arg-type]
    with pytest.raises(ProviderError, match="connection reset") as caught:
        broken.post_json("https://api.test/v1/x", {}, {}, 5.0)
    assert caught.value.retryable is True and caught.value.status is None
    with pytest.raises(ProviderError, match="timed out") as caught:
        list(broken.post_stream("https://api.test/v1/x", {}, {}, 5.0))
    assert caught.value.retryable is True
