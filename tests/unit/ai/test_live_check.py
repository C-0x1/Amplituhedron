"""Live check of the assistant: every step, failures that do not stop later steps, and redaction."""

from __future__ import annotations

import pytest

from amplituhedron.ai import live_check as module
from amplituhedron.ai.live_check import STEPS, CheckResult, format_results, main, run_live_check
from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.mock import mock_client, tool_call_reply

SECRET = "sk-test-SECRET-do-not-print-1234"
KEY_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "XAI_API_KEY",
    "AMPLITUHEDRON_AI_PROVIDER",
    "AMPLITUHEDRON_AI_BASE_URL",
    "AMPLITUHEDRON_AI_API_KEY",
)


def passing_script():
    return ["READY", tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2,4) has 33 positroid cells."]


@pytest.fixture
def no_keys(monkeypatch):
    """Remove every assistant key and provider setting from the environment."""
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)


def by_name(results):
    return {result.name: result for result in results}


def test_every_step_passes_with_a_scripted_mock():
    results = run_live_check(mock_client(passing_script()), allow_mock=True)
    assert tuple(result.name for result in results) == STEPS
    assert all(isinstance(result, CheckResult) and result.passed for result in results)
    assert all(result.seconds >= 0 for result in results)
    text = format_results(results)
    assert text.endswith("LIVE CHECK PASSED")
    assert all(line.startswith("PASS ") for line in text.splitlines()[:-1])


def test_details_name_the_provider_the_tool_and_the_usage():
    results = by_name(run_live_check(mock_client(passing_script()), allow_mock=True))
    assert results["provider"].detail == "provider mock, model mock-1"
    assert results["models"].detail == "1 model(s) listed"
    assert "count_cells was called" in results["tool-call"].detail
    assert "3 requests" in results["usage"].detail


def test_a_final_answer_without_33_fails_only_the_tool_call_step(monkeypatch, capsys):
    script = ["READY", tool_call_reply("count_cells", {"k": 2, "n": 4}), "There are many cells."]
    results = run_live_check(mock_client(script), allow_mock=True)
    assert [result.name for result in results if not result.passed] == ["tool-call"]
    assert "does not contain 33" in by_name(results)["tool-call"].detail

    monkeypatch.setattr(module, "_default_client", lambda: mock_client(list(script)))
    assert main(["--allow-mock"]) == 1
    output = capsys.readouterr().out
    assert output.rstrip().endswith("LIVE CHECK FAILED")
    assert output.count("FAIL ") == 1


def test_main_returns_zero_when_every_step_passes(monkeypatch, capsys):
    monkeypatch.setattr(module, "_default_client", lambda: mock_client(passing_script()))
    assert main(["--allow-mock"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("LIVE CHECK PASSED")


def test_without_a_key_the_provider_step_names_the_variable(no_keys):
    results = run_live_check()
    provider = by_name(results)["provider"]
    assert not provider.passed
    assert "OPENAI_API_KEY" in provider.detail
    assert [result.name for result in results] == list(STEPS)
    for name in ("models", "completion", "tool-call", "usage"):
        assert not by_name(results)[name].passed
        assert "no usable provider" in by_name(results)[name].detail
    assert by_name(results)["redaction"].passed
    assert format_results(results).endswith("LIVE CHECK FAILED")


def test_main_without_a_key_fails_and_does_not_use_the_mock(no_keys, capsys):
    assert main([]) == 1
    assert "FAIL provider" in capsys.readouterr().out


def test_an_answer_without_ready_fails_the_completion_step_and_later_steps_still_run():
    script = ["I am here", tool_call_reply("count_cells", {"k": 2, "n": 4}), "33"]
    results = by_name(run_live_check(mock_client(script), allow_mock=True))
    assert not results["completion"].passed
    assert "READY" in results["completion"].detail
    assert results["tool-call"].passed and results["usage"].passed


def test_an_answer_without_a_tool_call_fails_the_tool_call_step():
    results = by_name(run_live_check(mock_client(["ready", "It has 33 cells."]), allow_mock=True))
    assert results["completion"].passed
    assert not results["tool-call"].passed
    assert "did not call count_cells" in results["tool-call"].detail


def test_a_provider_error_is_recorded_and_never_raised():
    error = ProviderError(401, "the key was rejected", provider="mock")
    results = by_name(run_live_check(mock_client([error, error]), allow_mock=True))
    assert not results["completion"].passed
    assert "ProviderError" in results["completion"].detail
    assert not results["tool-call"].passed
    assert not results["usage"].passed
    assert "not positive" in results["usage"].detail


def test_key_material_in_an_error_is_masked(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    leaking = ProviderError(500, f"upstream echoed {SECRET}", provider="mock")
    results = run_live_check(mock_client([leaking, leaking]), allow_mock=True)
    text = format_results(results)
    assert SECRET not in text
    assert SECRET[:12] not in text
    assert by_name(results)["redaction"].passed


def test_the_redaction_step_fails_when_a_detail_holds_key_material(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr(module, "redact", lambda text: text)
    leaking = ProviderError(500, f"upstream echoed {SECRET}", provider="mock")
    results = by_name(run_live_check(mock_client([leaking, leaking]), allow_mock=True))
    assert not results["redaction"].passed
    assert "completion" in results["redaction"].detail


def test_format_results_of_nothing_is_a_failure():
    assert format_results([]) == "LIVE CHECK FAILED"


def test_allow_mock_without_a_key_is_a_labelled_offline_rehearsal(no_keys, capsys):
    assert main(["--allow-mock"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == module.REHEARSAL_NOTE
    assert lines[1].startswith("PASS provider: provider mock, model mock-1")
    assert any(line.startswith("PASS tool-call: count_cells was called") for line in lines)
    assert lines[-1] == "LIVE CHECK PASSED"


def test_allow_mock_does_not_replace_a_configured_provider(no_keys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    assert module._rehearsal_client() is None


def test_allow_mock_with_an_invalid_provider_setting_reports_the_error(no_keys, monkeypatch, capsys):
    monkeypatch.setenv("AMPLITUHEDRON_AI_PROVIDER", "nonsense")
    assert module._rehearsal_client() is None
    assert main(["--allow-mock"]) == 1
    output = capsys.readouterr().out
    assert module.REHEARSAL_NOTE not in output
    assert "FAIL provider" in output and "nonsense" in output
