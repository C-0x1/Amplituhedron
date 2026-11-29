"""A minimal Model Context Protocol server that offers the laboratory tools over standard input and output.

The server speaks JSON-RPC 2.0, one JSON message per line. It implements the part of the protocol
that a tool server needs: ``initialize``, ``notifications/initialized``, ``ping``, ``tools/list`` and
``tools/call``. Every tool of :mod:`amplituhedron.ai.toolkit` is offered, so a client that speaks the
protocol can compute exact values of matrices, cells, polytopes and amplitudes.

The outcome of a tool call is the JSON text of :func:`amplituhedron.ai.toolkit.call_tool`, which
includes the status label of the result. A tool that fails, for example because its arguments are
invalid, is reported inside the result with ``isError`` set, so that the caller can correct the call.
A request for a tool that does not exist is a protocol error.

Start the server with ``python -m amplituhedron.ai.mcp_server``. Nothing but protocol messages is
written to standard output; anything a tool prints goes to standard error.

Examples
--------
>>> reply = handle({"jsonrpc": "2.0", "id": 1, "method": "ping"})
>>> reply["result"]
{}
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable, Mapping
from typing import Any, TextIO

from amplituhedron import __version__
from amplituhedron.ai.toolkit import call_tool, export_mcp, registered_tools, tool_specs

__all__ = [
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "LATEST",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "SERVER_NAME",
    "SUPPORTED",
    "handle",
    "main",
    "serve",
]
__features__ = ("AI61",)

SUPPORTED = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
"""Protocol revisions the server accepts, oldest first."""

LATEST = SUPPORTED[-1]
"""The revision offered to a client that asks for one the server does not know."""

SERVER_NAME = "amplituhedron"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_INSTRUCTIONS = (
    "Tools compute exact values for positive Grassmannians, positroid cells, amplituhedra, canonical"
    " forms and amplitudes. Each tool result is JSON with the keys ok, result, status and tool; the"
    " status says how the value was obtained (for example exact, theorem, numeric or conjectural)."
    ' Labels are 1-based. Exact numbers are integers or strings such as "3/7".'
)


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _error(ident: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": message}}


def _initialize(params: Mapping[str, Any]) -> dict[str, Any]:
    requested = params.get("protocolVersion")
    version = requested if isinstance(requested, str) and requested in SUPPORTED else LATEST
    return {
        "protocolVersion": version,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": SERVER_NAME, "version": __version__},
        "instructions": _INSTRUCTIONS,
    }


def _ping(params: Mapping[str, Any]) -> dict[str, Any]:
    return {}


def _tools_list(params: Mapping[str, Any]) -> dict[str, Any]:
    return {"tools": export_mcp(tool_specs())}


def _tools_call(params: Mapping[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    arguments = params.get("arguments")
    if not isinstance(name, str) or not name:
        raise _RpcError(INVALID_PARAMS, "tools/call needs the name of a tool")
    if arguments is not None and not isinstance(arguments, Mapping):
        raise _RpcError(INVALID_PARAMS, "the arguments of a tool call must be an object")
    if name not in registered_tools():
        raise _RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
    with contextlib.redirect_stdout(sys.stderr):
        outcome = call_tool(name, arguments)
    return {
        "content": [{"type": "text", "text": json.dumps(outcome)}],
        "isError": not outcome["ok"],
    }


_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "initialize": _initialize,
    "ping": _ping,
    "tools/list": _tools_list,
    "tools/call": _tools_call,
}


def _valid_id(ident: Any) -> bool:
    return isinstance(ident, str | int | float) and not isinstance(ident, bool)


def handle(request: dict[str, Any]) -> dict[str, Any] | None:
    """Answer one JSON-RPC message, or return ``None`` when the message needs no reply.

    Notifications (messages without an ``id``) and responses never get a reply. Unknown methods are
    answered with the error ``-32601``, malformed requests with ``-32600`` and malformed parameters
    with ``-32602``. This function does not raise.

    Examples
    --------
    >>> reply = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
    ...                 "params": {"protocolVersion": "2025-06-18"}})
    >>> reply["result"]["protocolVersion"], reply["result"]["capabilities"]
    ('2025-06-18', {'tools': {}})
    >>> handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    True
    >>> handle({"jsonrpc": "2.0", "id": 2, "method": "no/such"})["error"]["code"]
    -32601
    """
    if not isinstance(request, dict):
        return _error(None, INVALID_REQUEST, "a message must be a JSON object")
    method = request.get("method")
    if not isinstance(method, str):
        if "result" in request or "error" in request:
            return None
        return _error(None, INVALID_REQUEST, "a request needs a method name")
    is_notification = "id" not in request
    ident = request.get("id")
    if not is_notification and not _valid_id(ident):
        return _error(None, INVALID_REQUEST, "the id of a request must be a string or a number")
    if request.get("jsonrpc") != "2.0":
        return None if is_notification else _error(ident, INVALID_REQUEST, 'jsonrpc must be "2.0"')
    if is_notification:
        return None
    handler = _HANDLERS.get(method)
    if handler is None:
        return _error(ident, METHOD_NOT_FOUND, f"Method not found: {method}")
    params = request.get("params", {})
    if not isinstance(params, Mapping):
        return _error(ident, INVALID_PARAMS, "params must be an object")
    try:
        result = handler(params)
    except _RpcError as exc:
        return _error(ident, exc.code, exc.message)
    except Exception as exc:
        return _error(ident, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def _answer(line: str) -> Any:
    try:
        message = json.loads(line)
    except ValueError:
        return _error(None, PARSE_ERROR, "Parse error: the line is not valid JSON")
    if isinstance(message, list):
        if not message:
            return _error(None, INVALID_REQUEST, "an empty batch is not a request")
        replies = [reply for reply in map(handle, message) if reply is not None]
        return replies or None
    return handle(message)


def serve(stdin: TextIO, stdout: TextIO) -> int:
    r"""Read one JSON message per line from ``stdin`` until it ends, and write the replies to ``stdout``.

    Blank lines are skipped. A line that is not valid JSON is answered with the error ``-32700``.
    Each reply is written on one line and flushed at once.

    Returns
    -------
    int
        The number of replies written.

    Examples
    --------
    >>> import io
    >>> out = io.StringIO()
    >>> serve(io.StringIO('{"jsonrpc": "2.0", "id": 7, "method": "ping"}\n'), out)
    1
    >>> out.getvalue()
    '{"jsonrpc":"2.0","id":7,"result":{}}\n'
    """
    written = 0
    for line in stdin:
        if not line.strip():
            continue
        reply = _answer(line)
        if reply is None:
            continue
        stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
        stdout.flush()
        written += 1
    return written


def main() -> int:
    """Serve on the standard streams of the process until standard input closes; return ``0``."""
    with contextlib.suppress(KeyboardInterrupt):
        serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through a subprocess in the tests
    raise SystemExit(main())
