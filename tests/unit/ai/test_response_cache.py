"""Response cache: hits and misses, key sensitivity, errors never cached, persistence and clearing."""

from __future__ import annotations

import pytest

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.config import AIConfig
from amplituhedron.ai.messages import (
    ChatResponse,
    ProviderError,
    ToolCall,
    ToolSpec,
    assistant,
    system,
    tool_result,
    user,
)
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.response_cache import CachedClient, cache_key
from amplituhedron.core.configuration import override
from amplituhedron.core.errors import ValidationError

TOOL = ToolSpec("count_cells", "Count cells.", {"type": "object", "properties": {"k": {"type": "integer"}}})


def test_second_identical_call_hits_and_a_changed_prompt_misses():
    provider = mock_client(script=["first answer", "second answer", "third answer"])
    cached = CachedClient(provider)
    assert cached.chat("same question") == "first answer"
    assert cached.chat("same question") == "first answer"
    assert (cached.hits, cached.misses) == (1, 1)
    assert cached.chat("a different question") == "second answer"
    assert (cached.hits, cached.misses) == (1, 2)
    assert len(provider.responder.calls) == 2
    assert cached.size == 2


def test_hits_return_equal_answers_and_no_continuation():
    provider = mock_client(script=[ChatResponse("x", continuation={"previous_response_id": "r1"})])
    cached = CachedClient(provider)
    first = cached.complete("q")
    second = cached.complete("q")
    assert first.continuation == {"previous_response_id": "r1"}
    assert second.text == "x"
    assert second.continuation is None


def test_keys_depend_on_model_tools_limits_temperature_and_continuation():
    messages = [system("be brief"), user("hi")]
    base = cache_key("openai", "m", messages, [TOOL], 100, 0.2, None)
    assert base == cache_key("openai", "m", list(messages), [TOOL], 100, 0.2, None)
    variants = [
        cache_key("xai", "m", messages, [TOOL], 100, 0.2, None),
        cache_key("openai", "other", messages, [TOOL], 100, 0.2, None),
        cache_key("openai", "m", messages, None, 100, 0.2, None),
        cache_key("openai", "m", messages, [TOOL], 200, 0.2, None),
        cache_key("openai", "m", messages, [TOOL], 100, 0.9, None),
        cache_key("openai", "m", messages, [TOOL], 100, 0.2, {"previous_response_id": "r"}),
        cache_key("openai", "m", [system("be verbose"), user("hi")], [TOOL], 100, 0.2, None),
    ]
    assert len({*variants, base}) == len(variants) + 1


def test_tool_results_are_part_of_the_key():
    call = ToolCall("call_1", "count_cells", {"k": 2})
    first = cache_key("p", "m", [user("q"), assistant("", [call]), tool_result("call_1", "33")])
    second = cache_key("p", "m", [user("q"), assistant("", [call]), tool_result("call_1", "34")])
    assert first != second


def test_the_default_output_limit_and_temperature_come_from_the_client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-Zx9fakeKEY0123456789abcdefQRST")
    from amplituhedron.ai.config import load_ai_config
    from amplituhedron.ai.transport import FakeTransport

    answer = {
        "model": "gpt-test",
        "choices": [{"message": {"content": "answer"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }
    transport = FakeTransport([("/chat/completions", answer), ("/chat/completions", answer)])
    client = ChatClient(load_ai_config(model="gpt-test", max_tokens=64, temperature=0.1), transport)
    cached = CachedClient(client)
    cached.complete("q")
    assert transport.requests[0]["payload"]["max_completion_tokens"] == 64
    assert cached.complete("q").text == "answer"
    assert len(transport.requests) == 1
    cached.complete("q", max_tokens=32)
    assert len(transport.requests) == 2
    assert transport.requests[1]["payload"]["max_completion_tokens"] == 32


def test_errors_are_never_cached():
    provider = mock_client(script=[ProviderError(503, "busy"), "recovered"])
    cached = CachedClient(provider)
    with pytest.raises(ProviderError):
        cached.chat("question")
    assert cached.size == 0
    assert cached.chat("question") == "recovered"
    assert (cached.hits, cached.misses) == (0, 2)


def test_persistent_file_is_reused_by_a_new_client(tmp_path):
    path = tmp_path / "answers.jsonl"
    first = CachedClient(mock_client(script=["stored once"]), path)
    assert first.chat("persist me") == "stored once"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    second_provider = mock_client(script=["never asked"])
    second = CachedClient(second_provider, path)
    assert second.size == 1
    assert second.chat("persist me") == "stored once"
    assert second.hits == 1 and second.misses == 0
    assert second_provider.responder.calls == []


def test_relative_paths_live_under_the_data_directory(tmp_path):
    with override(data_dir=tmp_path):
        cached = CachedClient(mock_client(script=["in folder"]), "session.jsonl")
        assert cached.chat("where") == "in folder"
    assert (tmp_path / "cache" / "session.jsonl").is_file()


def test_clear_forgets_answers_and_empties_the_file(tmp_path):
    path = tmp_path / "clear.jsonl"
    cached = CachedClient(mock_client(script=["one", "two"]), path)
    cached.chat("q")
    cached.chat("q")
    cached.clear()
    assert (cached.hits, cached.misses, cached.size) == (0, 0, 0)
    assert path.read_text(encoding="utf-8") == ""
    assert cached.chat("q") == "two"


def test_clear_without_a_file_only_resets_memory():
    cached = CachedClient(mock_client(script=["a", "b"]))
    cached.chat("q")
    cached.clear()
    assert cached.chat("q") == "b"


def test_damaged_cache_files_are_reported_with_the_line_number(tmp_path):
    path = tmp_path / "damaged.jsonl"
    path.write_text('{"key": "abc", "response": {"text": "ok"}}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="line 2"):
        CachedClient(mock_client(), path)


def test_empty_lines_in_a_cache_file_are_skipped(tmp_path):
    path = tmp_path / "blank.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    assert CachedClient(mock_client(), path).size == 0


def test_cache_key_for_clients_without_configuration_uses_overrides():
    class Bare:
        provider = "bare"
        model = "bare-model"

        def complete(self, messages, tools=None, continuation=None, **overrides):
            return ChatResponse("bare answer")

    cached = CachedClient(Bare())
    assert cached.complete("hi", max_tokens=5).text == "bare answer"
    assert cached.complete("hi", max_tokens=5).text == "bare answer"
    assert (cached.hits, cached.misses) == (1, 1)
    assert cached._model_in_use({"model": "chosen"}) == "chosen"
    assert cached._defaults() == (None, None)


def test_model_discovery_result_is_used_in_the_key():
    config = AIConfig("mock", "mock-1", "", "mock")
    client = ChatClient(config)
    cached = CachedClient(client)
    cached.chat("hello")
    assert cached.hits == 0 and cached.misses == 1
    assert cached._model_in_use({}) == "mock-1"
