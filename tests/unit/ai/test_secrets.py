"""Secret hygiene: .env loading, key lookup, fingerprints, header scrubbing and redaction."""

from __future__ import annotations

import json
import os

import pytest

from amplituhedron.ai.secrets import (
    KEY_VARIABLES,
    get_key,
    key_fingerprint,
    load_dotenv,
    redact,
    scrub_headers,
)

FAKE_OPENAI = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
FAKE_ANTHROPIC = "sk-ant-api03-fakeKEY0123456789abcdefUVWX"
FAKE_XAI = "xai-fakeKEY0123456789abcdefghijklmn"


def test_redact_hides_a_key_inside_a_sentence():
    for key in (FAKE_OPENAI, FAKE_ANTHROPIC, FAKE_XAI):
        text = redact(f"The request with key {key} failed, please retry.")
        assert key not in text
        assert text == "The request with key *** failed, please retry."


def test_redact_hides_a_key_inside_a_json_string():
    payload = json.dumps({"headers": {"Authorization": f"Bearer {FAKE_OPENAI}", "x-api-key": FAKE_ANTHROPIC}})
    cleaned = redact(payload)
    assert FAKE_OPENAI not in cleaned and FAKE_ANTHROPIC not in cleaned
    assert json.loads(cleaned) == {"headers": {"Authorization": "Bearer ***", "x-api-key": "***"}}


def test_redact_hides_environment_keys_of_any_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unusual-format-key-12345")
    monkeypatch.setenv("CUSTOM_GATEWAY_API_KEY", "gateway/secret+value==")
    text = redact("keys: unusual-format-key-12345 and gateway/secret+value== end")
    assert text == "keys: *** and *** end"


def test_redact_ignores_short_environment_values_and_ordinary_words(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "abc")
    sentence = "abc: the risk-assessment of the task-force-management-committee is public"
    assert redact(sentence) == sentence
    assert redact("Bearer of good news") == "Bearer of good news"


def test_redact_accepts_non_strings():
    assert redact(12345) == "12345"  # type: ignore[arg-type]


def test_load_dotenv_sets_new_variables_and_never_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("AMP_TEST_EXISTING", "from-the-shell")
    for name in (
        "AMP_TEST_PLAIN",
        "AMP_TEST_QUOTED",
        "AMP_TEST_SINGLE",
        "AMP_TEST_EXPORTED",
        "AMP_TEST_COMMENTED",
    ):
        monkeypatch.delenv(name, raising=False)
    file = tmp_path / ".env"
    file.write_text(
        "# a comment\n"
        "\n"
        "AMP_TEST_EXISTING=from-the-file\n"
        "AMP_TEST_PLAIN = plain value \n"
        'AMP_TEST_QUOTED="quoted # not a comment"\n'
        "AMP_TEST_SINGLE='single'\n"
        "export AMP_TEST_EXPORTED=exported\n"
        "AMP_TEST_COMMENTED=value # trailing comment\n"
        "this line is not an assignment\n",
        encoding="utf-8",
    )
    loaded = load_dotenv(file)
    try:
        assert loaded == [
            "AMP_TEST_PLAIN",
            "AMP_TEST_QUOTED",
            "AMP_TEST_SINGLE",
            "AMP_TEST_EXPORTED",
            "AMP_TEST_COMMENTED",
        ]
        assert os.environ["AMP_TEST_EXISTING"] == "from-the-shell"
        assert os.environ["AMP_TEST_PLAIN"] == "plain value"
        assert os.environ["AMP_TEST_QUOTED"] == "quoted # not a comment"
        assert os.environ["AMP_TEST_SINGLE"] == "single"
        assert os.environ["AMP_TEST_EXPORTED"] == "exported"
        assert os.environ["AMP_TEST_COMMENTED"] == "value"
    finally:
        for name in loaded:
            monkeypatch.delenv(name, raising=False)


def test_load_dotenv_with_a_missing_file_does_nothing(tmp_path):
    assert load_dotenv(tmp_path / "absent.env") == []


@pytest.mark.parametrize(("provider", "variable"), sorted(KEY_VARIABLES.items()))
def test_get_key_reads_the_provider_variable(monkeypatch, provider, variable):
    monkeypatch.delenv(variable, raising=False)
    assert get_key(provider) is None
    monkeypatch.setenv(variable, f"  {FAKE_OPENAI}  ")
    assert get_key(provider) == FAKE_OPENAI
    monkeypatch.setenv(variable, "   ")
    assert get_key(provider) is None


def test_get_key_of_unknown_or_mock_provider_is_none(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI)
    assert get_key("mock") is None
    assert get_key("no-such-provider") is None


def test_key_fingerprint_shows_only_the_last_four_characters():
    fingerprint = key_fingerprint(FAKE_OPENAI)
    assert fingerprint == "...QRST"
    assert FAKE_OPENAI[:-4] not in fingerprint
    assert key_fingerprint("") == "not set"
    assert key_fingerprint(None) == "not set"
    assert key_fingerprint("tiny-key") == "***"


def test_scrub_headers_masks_credentials_and_keeps_the_rest():
    headers = {
        "Authorization": f"Bearer {FAKE_OPENAI}",
        "X-Api-Key": FAKE_ANTHROPIC,
        "Content-Type": "application/json",
        "X-Debug": f"sent with {FAKE_XAI}",
    }
    scrubbed = scrub_headers(headers)
    assert scrubbed == {
        "Authorization": "***",
        "X-Api-Key": "***",
        "Content-Type": "application/json",
        "X-Debug": "sent with ***",
    }
    assert headers["X-Api-Key"] == FAKE_ANTHROPIC
