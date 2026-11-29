"""Tests of the ``info`` and ``doctor`` commands."""

from __future__ import annotations

import json

import pytest

from amplituhedron import __version__
from amplituhedron.cli.app import main
from amplituhedron.cli.commands import info as info_module
from amplituhedron.core.configuration import override

SECRET = "sk-test-SECRET-do-not-print-1234"


@pytest.fixture
def no_keys(monkeypatch):
    """Remove every AI key and provider setting from the environment."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "AMPLITUHEDRON_AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def test_info_json_has_no_key_material(monkeypatch, capsys):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "AMPLITUHEDRON_AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    assert main(["info", "--json"]) == 0
    output = capsys.readouterr().out
    assert SECRET not in output
    assert SECRET[:12] not in output
    payload = json.loads(output)
    assert payload["ai"]["key_variable"] == "OPENAI_API_KEY"
    assert payload["ai"]["key_set"] is True


def test_info_text_reports_the_version_and_mock_provider(no_keys, capsys):
    assert main(["info"]) == 0
    text = capsys.readouterr().out
    assert f"amplituhedron {__version__}" in text
    assert "AI provider: mock" in text
    assert "key in" not in text


def test_info_lists_the_data_directory(no_keys, tmp_path, capsys):
    with override(data_dir=tmp_path / "amplituhedron-data"):
        assert main(["info", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data_directory"].endswith("amplituhedron-data")


def test_doctor_passes_on_a_working_installation(no_keys, tmp_path, capsys):
    with override(data_dir=tmp_path / "data"):
        assert main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    names = {check["name"]: check["status"] for check in payload["checks"]}
    assert names["exact computation"] == "ok"
    assert names["AI settings"] == "ok"


def test_doctor_fails_when_a_core_package_is_missing(no_keys, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(info_module, "_version", lambda name: None)
    with override(data_dir=tmp_path / "data"):
        assert main(["doctor"]) == 1
    assert "[fail] core packages" in capsys.readouterr().out


def test_help_lists_both_commands(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert "info" in text and "doctor" in text
