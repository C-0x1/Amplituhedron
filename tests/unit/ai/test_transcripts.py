"""Transcripts: redacted records in the experiment registry, newest first, with an opt-out."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.config import AIConfig
from amplituhedron.ai.messages import ToolCall, Usage, assistant, system, tool_result, user
from amplituhedron.ai.transcripts import TRANSCRIPT_TASK, TranscriptLogger
from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.registry import ExperimentRegistry

SECRET = "sk-" + "Zx9Qw8Er7Ty6" * 2
TOOL_EVENT = {
    "name": "count_cells",
    "arguments": {"k": 2, "n": 4},
    "result": {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"},
}


@pytest.fixture
def registry():
    with ExperimentRegistry(":memory:") as store:
        yield store


def test_a_transcript_is_written_to_an_in_memory_registry(registry):
    logger = TranscriptLogger(registry)
    conversation = [
        system("Be exact."),
        user("How many cells does Gr(2, 4) have?"),
        assistant("", [ToolCall("call_1", "count_cells", {"k": 2, "n": 4})]),
        tool_result("call_1", json.dumps(TOOL_EVENT["result"])),
    ]
    record_id = logger.log(
        "AI21",
        conversation,
        "Gr(2, 4) has 33 cells.",
        tool_events=[TOOL_EVENT],
        model="mock-1",
        provider="mock",
        prompt_hash="abc123",
        usage=Usage(40, 9),
    )
    assert record_id in registry
    record = registry.get(record_id)
    assert record.config.task == TRANSCRIPT_TASK == "ai-transcript"
    assert record.config.name == "AI21"
    assert record.status == "done"
    assert record.started == record.finished
    (entry,) = logger.latest_transcripts(1)
    assert entry["id"] == record_id
    assert entry["feature"] == "AI21"
    assert entry["model"] == "mock-1" and entry["provider"] == "mock"
    assert entry["prompt_hash"] == "abc123"
    assert entry["response_text"] == "Gr(2, 4) has 33 cells."
    assert entry["usage"] == {"input_tokens": 40, "output_tokens": 9}
    assert entry["tool_events"] == [TOOL_EVENT]
    assert [message["role"] for message in entry["messages"]] == ["system", "user", "assistant", "tool"]
    assert entry["messages"][2]["tool_calls"][0]["name"] == "count_cells"


def test_keys_are_redacted_in_every_string(registry, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "plain-secret-value-123")
    logger = TranscriptLogger(registry)
    event = {
        "name": "echo",
        "arguments": {"text": f"Bearer {SECRET}"},
        "result": {"ok": True, "result": SECRET},
    }
    record_id = logger.log(
        "AI21",
        [user(f"my key is {SECRET} and also plain-secret-value-123")],
        f"You sent {SECRET}.",
        tool_events=[event],
        model=f"model-{SECRET}",
        prompt_hash="h",
    )
    stored = json.dumps(registry.get(record_id).to_dict())
    assert SECRET not in stored
    assert "plain-secret-value-123" not in stored
    entry = logger.latest_transcripts(1)[0]
    assert entry["messages"][0]["content"] == "my key is *** and also ***"
    assert entry["response_text"] == "You sent ***."
    assert entry["tool_events"][0]["result"]["result"] == "***"
    assert entry["model"] == "model-***"


def test_latest_transcripts_are_newest_first_and_ignore_other_runs(registry):
    from amplituhedron.experiments.config import ExperimentConfig
    from amplituhedron.experiments.runner import ExperimentRunner

    ExperimentRunner(ExperimentConfig("census", "cell_census", {"k": 1, "n": 3}), registry).run()
    logger = TranscriptLogger(registry)
    for index in range(4):
        logger.log(f"AI2{index}", [user(f"question {index}")], f"answer {index}")
    assert len(registry) == 5
    assert [entry["response_text"] for entry in logger.latest_transcripts(3)] == [
        "answer 3",
        "answer 2",
        "answer 1",
    ]
    assert len(logger.latest_transcripts()) == 4
    assert len(logger.latest_transcripts(50)) == 4


def test_a_disabled_logger_stores_nothing(registry):
    logger = TranscriptLogger(registry, enabled=False)
    assert logger.log("AI21", [user("question")], "answer") is None
    assert len(registry) == 0
    assert logger.latest_transcripts() == []


def test_the_configuration_can_opt_out(registry):
    quiet = AIConfig(provider="mock", model="mock-1", base_url="", wire="mock", store_transcripts=False)
    loud = AIConfig(provider="mock", model="mock-1", base_url="", wire="mock")
    assert TranscriptLogger.from_config(quiet, registry).enabled is False
    assert TranscriptLogger.from_config(loud, registry).enabled is True
    assert TranscriptLogger.from_config(quiet, registry).log("AI21", [user("q")], "a") is None
    assert len(registry) == 0


def test_the_default_registry_lives_in_the_data_directory():
    logger = TranscriptLogger()
    record_id = logger.log("AI21", [user("question")], "answer")
    assert (get_config().data_dir / "registry.sqlite").is_file()
    assert logger.latest_transcripts(1)[0]["id"] == record_id
    with ExperimentRegistry() as store:
        assert record_id in store


def test_messages_may_be_plain_dictionaries(registry):
    logger = TranscriptLogger(registry)
    logger.log("AI21", [{"role": "user", "content": "plain"}], "answer")
    assert logger.latest_transcripts(1)[0]["messages"] == [{"role": "user", "content": "plain"}]


def test_invalid_calls_are_rejected(registry):
    logger = TranscriptLogger(registry)
    with pytest.raises(ValidationError, match="feature id"):
        logger.log("", [user("q")], "a")
    with pytest.raises(ValidationError, match="n >= 1"):
        logger.latest_transcripts(0)
