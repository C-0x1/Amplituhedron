"""The MCP server: the handshake, the tool list, tool calls, errors and the line loop."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

import amplituhedron
import amplituhedron.ai.mcp_server as server
from amplituhedron.ai.mcp_server import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LATEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    SUPPORTED,
    handle,
    main,
    serve,
)
from amplituhedron.ai.toolkit import registered_tools


def _request(method: str, params: dict | None = None, ident: int | str = 1) -> dict:
    message: dict = {"jsonrpc": "2.0", "id": ident, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _call(name: str, arguments: dict | None = None) -> dict:
    params: dict = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return handle(_request("tools/call", params))


def test_initialize_echoes_a_supported_protocol_version():
    reply = handle(_request("initialize", {"protocolVersion": "2025-06-18"}))
    assert reply["jsonrpc"] == "2.0" and reply["id"] == 1
    result = reply["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["capabilities"] == {"tools": {}}
    assert result["serverInfo"] == {"name": "amplituhedron", "version": amplituhedron.__version__}


@pytest.mark.parametrize("version", SUPPORTED)
def test_every_supported_version_is_echoed(version):
    assert (
        handle(_request("initialize", {"protocolVersion": version}))["result"]["protocolVersion"] == version
    )


@pytest.mark.parametrize("params", [{"protocolVersion": "1999-01-01"}, {"protocolVersion": 3}, {}])
def test_an_unknown_or_missing_version_is_answered_with_the_newest(params):
    assert handle(_request("initialize", params))["result"]["protocolVersion"] == LATEST == "2025-11-25"


def test_the_initialized_notification_gets_no_reply():
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_no_notification_is_answered_even_for_an_unknown_method():
    assert handle({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}) is None
    assert handle({"jsonrpc": "2.0", "method": "no/such"}) is None


def test_ping_returns_an_empty_result():
    assert handle(_request("ping", ident="abc")) == {"jsonrpc": "2.0", "id": "abc", "result": {}}


def test_tools_list_offers_at_least_twenty_tools_each_with_an_input_schema():
    tools = handle(_request("tools/list"))["result"]["tools"]
    assert len(tools) >= 20
    assert len(tools) == len(registered_tools())
    for entry in tools:
        assert set(entry) == {"name", "description", "inputSchema"}
        assert entry["description"]
        assert entry["inputSchema"]["type"] == "object"


def test_calling_count_cells_returns_33_as_text_without_an_error():
    result = _call("count_cells", {"k": 2, "n": 4})["result"]
    assert result["isError"] is False
    (item,) = result["content"]
    assert item["type"] == "text" and "33" in item["text"]
    assert json.loads(item["text"]) == {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"}


def test_a_tool_that_rejects_its_arguments_is_reported_inside_the_result():
    result = _call("count_cells", {"k": 2})["result"]
    assert result["isError"] is True
    outcome = json.loads(result["content"][0]["text"])
    assert outcome["ok"] is False and outcome["error"] == "ValidationError"


def test_an_unknown_tool_is_a_protocol_error():
    error = _call("no_such_tool")["error"]
    assert error["code"] == INVALID_PARAMS == -32602
    assert "Unknown tool: no_such_tool" in error["message"]


@pytest.mark.parametrize(
    "params", [{}, {"name": 7}, {"name": ""}, {"name": "count_cells", "arguments": [2, 4]}]
)
def test_malformed_tool_calls_are_invalid_params(params):
    assert handle(_request("tools/call", params))["error"]["code"] == INVALID_PARAMS


def test_params_that_are_not_an_object_are_invalid_params():
    reply = handle({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]})
    assert reply["error"]["code"] == INVALID_PARAMS


def test_an_unknown_method_is_answered_with_method_not_found():
    reply = handle(_request("resources/list", ident=9))
    assert reply["id"] == 9
    assert reply["error"]["code"] == METHOD_NOT_FOUND == -32601
    assert "resources/list" in reply["error"]["message"]


@pytest.mark.parametrize(
    "message",
    [
        [1, 2],
        "ping",
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0", "id": None, "method": "ping"},
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "1.0", "id": 1, "method": "ping"},
        {"id": 1, "method": "ping"},
    ],
)
def test_malformed_requests_are_answered_with_invalid_request(message):
    assert handle(message)["error"]["code"] == INVALID_REQUEST == -32600


def test_responses_from_the_client_are_ignored():
    assert handle({"jsonrpc": "2.0", "id": 1, "result": {}}) is None
    assert handle({"jsonrpc": "2.0", "id": 1, "error": {"code": 1, "message": "x"}}) is None


def test_a_failure_inside_a_handler_is_an_internal_error(monkeypatch):
    def broken():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(server, "tool_specs", broken)
    error = handle(_request("tools/list"))["error"]
    assert error["code"] == INTERNAL_ERROR
    assert "registry unavailable" in error["message"]


def test_serve_processes_three_lines_and_writes_two_replies():
    lines = [
        json.dumps(_request("initialize", {"protocolVersion": "2025-06-18"}, ident=1)),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(_request("tools/call", {"name": "count_cells", "arguments": {"k": 2, "n": 4}}, ident=2)),
    ]
    out = io.StringIO()
    assert serve(io.StringIO("\n".join(lines) + "\n"), out) == 2
    written = out.getvalue().splitlines()
    assert len(written) == 2
    first, second = (json.loads(line) for line in written)
    assert first["id"] == 1 and first["result"]["protocolVersion"] == "2025-06-18"
    assert second["id"] == 2 and "33" in second["result"]["content"][0]["text"]


def test_serve_answers_a_line_that_is_not_json_with_a_parse_error_and_skips_blank_lines():
    out = io.StringIO()
    assert serve(io.StringIO("\n{not json\n   \n"), out) == 1
    reply = json.loads(out.getvalue())
    assert reply["id"] is None and reply["error"]["code"] == PARSE_ERROR == -32700


def test_serve_answers_a_batch_with_one_array_and_an_empty_batch_with_an_error():
    batch = [_request("ping", ident=1), {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    out = io.StringIO()
    assert serve(io.StringIO(json.dumps(batch) + "\n[]\n"), out) == 2
    first, second = (json.loads(line) for line in out.getvalue().splitlines())
    assert first == [{"jsonrpc": "2.0", "id": 1, "result": {}}]
    assert second["error"]["code"] == INVALID_REQUEST


def test_a_batch_of_notifications_gets_no_reply():
    batch = [{"jsonrpc": "2.0", "method": "notifications/initialized"}]
    out = io.StringIO()
    assert serve(io.StringIO(json.dumps(batch) + "\n"), out) == 0
    assert out.getvalue() == ""


def test_every_reply_is_one_line_of_json():
    out = io.StringIO()
    serve(io.StringIO(json.dumps(_request("tools/list")) + "\n"), out)
    text = out.getvalue()
    assert text.endswith("\n") and text.count("\n") == 1


def test_what_a_tool_prints_does_not_reach_standard_output(monkeypatch, capsys):
    def noisy(name, arguments=None):
        print("debug output of a tool")
        return {"ok": True, "result": 1, "status": "exact", "tool": name}

    monkeypatch.setattr(server, "call_tool", noisy)
    result = _call("count_cells", {"k": 2, "n": 4})["result"]
    captured = capsys.readouterr()
    assert result["isError"] is False
    assert captured.out == ""
    assert "debug output of a tool" in captured.err


def test_main_serves_the_standard_streams(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_request("ping")) + "\n"))
    monkeypatch.setattr(sys, "stdout", out)
    assert main() == 0
    assert json.loads(out.getvalue()) == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_main_ends_quietly_on_a_keyboard_interrupt(monkeypatch):
    def interrupted(stdin, stdout):
        raise KeyboardInterrupt

    monkeypatch.setattr(server, "serve", interrupted)
    assert main() == 0


def test_the_module_runs_as_a_program_and_writes_only_protocol_messages():
    lines = [
        json.dumps(_request("initialize", {"protocolVersion": "2025-06-18"}, ident=1)),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(_request("tools/list", ident=2)),
    ]
    done = subprocess.run(
        [sys.executable, "-m", "amplituhedron.ai.mcp_server"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2]
    assert len(replies[1]["result"]["tools"]) >= 20
