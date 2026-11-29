"""Tests of the ``ai`` command, using the offline mock provider."""

from __future__ import annotations

import io
import json
import sys

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.cli.app import main
from amplituhedron.cli.commands import ai as ai_module


@pytest.fixture(autouse=True)
def mock_provider(monkeypatch):
    """Every test runs with no key and no provider override, so the mock provider answers."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "AMPLITUHEDRON_AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def test_ask_with_the_mock_prints_a_status_line(capsys):
    assert main(["ai", "ask", "how many cells"]) == 0
    text = capsys.readouterr().out
    assert "Status:" in text
    assert "offline mock provider" in text


def test_ask_json_carries_the_label_and_the_provider(capsys):
    assert main(["ai", "ask", "how many cells", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == Label.UNVERIFIED.value
    assert payload["provider"] == "mock"


def test_explain_cell_prints_a_graded_answer(capsys):
    assert main(["ai", "explain-cell", "3,4,5,6"]) == 0
    assert "Status:" in capsys.readouterr().out


def test_explain_cell_rejects_a_non_integer_window(capsys):
    assert main(["ai", "explain-cell", "3,x"]) == 2
    assert capsys.readouterr().err.startswith("amplituhedron: error:")


def test_models_lists_the_mock_model(capsys):
    assert main(["ai", "models", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "mock"
    assert any(row["model"] == "mock-1" for row in payload["models"])


def test_budget_reports_the_default_token_budget(capsys):
    assert main(["ai", "budget"]) == 0
    assert "token budget 200000" in capsys.readouterr().out


def test_mcp_answers_a_ping_on_standard_input(monkeypatch, capsys):
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(request))
    assert main(["ai", "mcp"]) == 0
    reply = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert reply["id"] == 1 and "result" in reply


def test_the_module_declares_its_feature_id():
    assert ai_module.__features__ == ("AI64",)


def test_help_lists_every_action(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["ai", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for action in ("ask", "explain-cell", "models", "budget", "mcp"):
        assert action in text
