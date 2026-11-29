"""Tests of the ``verify`` command: the offline self-test, its JSON form and the appended live check."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from amplituhedron.ai.live_check import run_live_check
from amplituhedron.ai.mock import mock_client, tool_call_reply
from amplituhedron.cli.app import main
from amplituhedron.cli.commands import verify as verify_module

REPO = Path(__file__).resolve().parents[4]
SECRET = "sk-test-SECRET-do-not-print-1234"
KEY_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "XAI_API_KEY",
    "AMPLITUHEDRON_AI_PROVIDER",
    "AMPLITUHEDRON_AI_BASE_URL",
    "AMPLITUHEDRON_AI_API_KEY",
)
ITEM_NAMES = [
    "sub-packages",
    "feature registry",
    "cell count",
    "benchmarks",
    "pentagon form",
    "optional packages",
    "assistant provider",
]


@pytest.fixture
def no_keys(monkeypatch):
    """Remove every assistant key and provider setting from the environment."""
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)


def scripted_live(final_answer):
    script = ["READY", tool_call_reply("count_cells", {"k": 2, "n": 4}), final_answer]
    return lambda: [
        {"name": f"live: {r.name}", "passed": r.passed, "detail": r.detail, "seconds": r.seconds}
        for r in run_live_check(mock_client(script), allow_mock=True)
    ]


def test_verify_passes_and_prints_one_line_per_item(no_keys, capsys):
    assert main(["verify"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "SELF-TEST PASSED"
    assert [line.split(":")[0] for line in lines[:-1]] == [f"PASS {name}" for name in ITEM_NAMES]
    text = "\n".join(lines)
    assert "Gr(2, 4) has 33 positroid cells" in text
    assert "13/18000" in text
    assert "provider mock" in text


def test_verify_json_lists_items_with_name_and_passed(no_keys, capsys):
    assert main(["verify", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert [item["name"] for item in payload["items"]] == ITEM_NAMES
    assert all(item["passed"] is True and item["detail"] for item in payload["items"])


def test_optional_packages_are_reported_and_never_fail(no_keys, monkeypatch, capsys):
    monkeypatch.setattr(verify_module.importlib.util, "find_spec", lambda name: None)
    assert main(["verify", "--json"]) == 0
    items = {item["name"]: item for item in json.loads(capsys.readouterr().out)["items"]}
    assert items["optional packages"]["passed"] is True
    assert "pyvista not installed" in items["optional packages"]["detail"]


def test_the_provider_is_named_without_key_material(no_keys, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    assert main(["verify"]) == 0
    output = capsys.readouterr().out
    assert "provider openai" in output
    assert "key variable OPENAI_API_KEY is set" in output
    assert SECRET not in output and SECRET[:12] not in output


def test_a_failing_item_fails_the_self_test(no_keys, monkeypatch, capsys):
    def wrong():
        raise AssertionError("count_cells(2, 4) returned 32, expected 33")

    checks = tuple((name, wrong if name == "cell count" else check) for name, check in verify_module._CHECKS)
    monkeypatch.setattr(verify_module, "_CHECKS", checks)
    assert main(["verify"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "SELF-TEST FAILED"
    assert "FAIL cell count: count_cells(2, 4) returned 32, expected 33" in lines
    assert sum(line.startswith("FAIL ") for line in lines) == 1


def test_an_unexpected_error_is_reported_as_a_failed_item(no_keys, monkeypatch, capsys):
    def broken():
        raise RuntimeError("engine unavailable")

    monkeypatch.setattr(verify_module, "_CHECKS", (("benchmarks", broken),))
    assert main(["verify"]) == 1
    assert "FAIL benchmarks: RuntimeError: engine unavailable" in capsys.readouterr().out


def test_verify_live_appends_the_live_results(no_keys, monkeypatch, capsys):
    monkeypatch.setattr(verify_module, "_live_items", scripted_live("Gr(2,4) has 33 positroid cells."))
    assert main(["verify", "--live"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == ["LIVE CHECK PASSED", "SELF-TEST PASSED"]
    live = [line for line in lines if line.startswith("PASS live: ")]
    assert [line.split(":")[1].strip() for line in live] == [
        "provider",
        "models",
        "completion",
        "tool-call",
        "usage",
        "redaction",
    ]


def test_verify_live_fails_when_a_live_step_fails(no_keys, monkeypatch, capsys):
    monkeypatch.setattr(verify_module, "_live_items", scripted_live("There are many cells."))
    assert main(["verify", "--live", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    failed = [item["name"] for item in payload["items"] if not item["passed"]]
    assert failed == ["live: tool-call"]


def test_verify_live_without_a_key_fails_at_the_provider_step(no_keys, capsys):
    assert main(["verify", "--live"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("FAIL live: provider") and "OPENAI_API_KEY" in line for line in lines)
    assert lines[-2:] == ["LIVE CHECK FAILED", "SELF-TEST FAILED"]


def test_verify_script_is_valid_bash_and_executable():
    script = REPO / "scripts" / "verify.sh"
    assert script.is_file()
    assert script.stat().st_mode & 0o111, "scripts/verify.sh must be executable"
    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "python scripts/check.py full" in text and "amplituhedron verify" in text
    assert text.rstrip().endswith('echo "ALL CHECKS PASSED"')
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    assert subprocess.run([bash, "-n", str(script)], check=False).returncode == 0
