"""The copilot entry point: prompt assembly, the three exchange modes, grading and transcripts."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.client import ChatClient, get_client
from amplituhedron.ai.config import AIConfig
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.messages import ChatResponse, Usage
from amplituhedron.ai.mock import MockProvider, mock_client, tool_call_reply
from amplituhedron.ai.prompts import (
    LAB_ASSISTANT,
    PromptTemplate,
    get_prompt,
    register_prompt,
    unregister_prompt,
)
from amplituhedron.ai.transcripts import TranscriptLogger
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.registry import ExperimentRegistry

EVIDENCE = [
    {
        "name": "count_cells",
        "arguments": {"k": 2, "n": 4},
        "result": {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"},
    }
]
SCHEMA = {"type": "object", "properties": {"cells": {"type": "integer"}}, "required": ["cells"]}


@pytest.fixture
def prompt():
    template = register_prompt(
        PromptTemplate("probe-count", "1", "Report the number of positroid cells of Gr({{k}}, {{n}}).")
    )
    yield template
    unregister_prompt(template.name)


@pytest.fixture
def logger():
    with ExperimentRegistry(":memory:") as registry:
        yield TranscriptLogger(registry)


def test_a_scripted_reply_becomes_a_labelled_result_with_a_transcript(prompt, logger):
    client = mock_client([ChatResponse("Gr(2, 4) has 33 positroid cells.", usage=Usage(200, 12))])
    result = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=client, evidence=EVIDENCE, logger=logger
    )
    assert isinstance(result, AIResult)
    assert result.feature == "AI21"
    assert result.text == "Gr(2, 4) has 33 positroid cells."
    assert result.label is Label.VERIFIED
    assert result.evidence == EVIDENCE
    assert result.warnings == []
    assert result.usage == Usage(200, 12)
    assert result.model == "mock-1" and result.provider == "mock"
    (entry,) = logger.latest_transcripts()
    assert entry["feature"] == "AI21"
    assert entry["prompt_hash"] == prompt.template_hash
    assert entry["response_text"] == result.text
    assert entry["tool_events"] == EVIDENCE
    assert entry["model"] == "mock-1"
    assert [message["role"] for message in entry["messages"]] == ["system", "user"]


def test_the_system_prompt_precedes_the_rendered_prompt(prompt, logger):
    client = mock_client(["33"])
    run_copilot("AI21", "probe-count", {"k": 2, "n": 4}, client=client, evidence=EVIDENCE, logger=logger)
    system_message, user_message = client.responder.calls[0]["messages"]
    assert system_message.role == "system"
    assert system_message.content == get_prompt(LAB_ASSISTANT).render()
    assert user_message.content == "Report the number of positroid cells of Gr(2, 4)."
    assert client.responder.calls[0]["tools"] == []


def test_a_new_number_makes_the_result_unverified(prompt, logger):
    client = mock_client(["Gr(2, 4) has 33 positroid cells and 5 facets."])
    result = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=client, evidence=EVIDENCE, logger=logger
    )
    assert result.label is Label.UNVERIFIED
    assert result.warnings == ["numbers without supporting computation: 5"]


def test_without_evidence_the_answer_is_unverified(prompt, logger):
    result = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=mock_client(["33 cells."]), logger=logger
    )
    assert result.label is Label.UNVERIFIED
    assert result.evidence == []


def test_tools_run_the_agent_and_its_calls_become_evidence(prompt, logger):
    client = mock_client(
        [tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2, 4) has 33 positroid cells."]
    )
    result = run_copilot(
        "AI12", "probe-count", {"k": 2, "n": 4}, client=client, tools=["count_cells"], logger=logger
    )
    assert result.label is Label.VERIFIED
    assert result.evidence == EVIDENCE
    assert [spec.name for spec in client.responder.calls[0]["tools"]] == ["count_cells"]
    entry = logger.latest_transcripts(1)[0]
    assert [message["role"] for message in entry["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert entry["tool_events"] == EVIDENCE


def test_caller_evidence_and_tool_calls_are_combined(prompt, logger):
    local = {"name": "dimension", "result": 4}
    client = mock_client(
        [tool_call_reply("count_cells", {"k": 2, "n": 4}), "33 cells; the top cell has dimension 4."]
    )
    result = run_copilot(
        "AI12",
        "probe-count",
        {"k": 2, "n": 4},
        client=client,
        tools=["count_cells"],
        evidence=[local],
        logger=logger,
    )
    assert result.evidence == [local, *EVIDENCE]
    assert result.label is Label.VERIFIED


def test_reaching_the_step_limit_is_reported(prompt, logger):
    script = [tool_call_reply("count_cells", {"k": 2, "n": 4}, call_id=f"c{i}") for i in range(3)]
    result = run_copilot(
        "AI12",
        "probe-count",
        {"k": 2, "n": 4},
        client=mock_client(script),
        tools=["count_cells"],
        max_steps=2,
        logger=logger,
    )
    assert result.text == ""
    assert result.warnings == ["the limit of 2 model requests was reached before a final answer"]
    assert len(result.evidence) == 2


def test_truncated_answers_are_reported_in_both_text_modes(prompt, logger):
    cut = ChatResponse("Gr(2, 4) has", stop_reason="length")
    plain = run_copilot("AI21", "probe-count", {"k": 2, "n": 4}, client=mock_client([cut]), logger=logger)
    agent = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=mock_client([cut]), tools=[], logger=logger
    )
    assert plain.warnings[0] == agent.warnings[0] == "the answer was cut off by the output limit"


def test_a_schema_returns_validated_data_after_a_repair(prompt, logger):
    client = mock_client(['{"cells": "many"}', '```json\n{"cells": 33}\n```'])
    result = run_copilot(
        "AI13",
        "probe-count",
        {"k": 2, "n": 4},
        client=client,
        schema=SCHEMA,
        evidence=EVIDENCE,
        logger=logger,
    )
    assert result.data == {"cells": 33}
    assert json.loads(result.text) == {"cells": 33}
    assert result.label is Label.VERIFIED
    assert len(client.responder.calls) == 2
    assert "JSON Schema" in client.responder.calls[0]["messages"][1].content


def test_a_schema_that_is_never_satisfied_raises(prompt, logger):
    client = mock_client(["no", "still no", "never"])
    with pytest.raises(ValidationError, match="no valid JSON"):
        run_copilot("AI13", "probe-count", {"k": 2, "n": 4}, client=client, schema=SCHEMA, logger=logger)
    assert logger.latest_transcripts() == []


def test_known_citations_are_kept_and_unknown_ones_removed(prompt, logger):
    client = mock_client(["Positroid cells are classified in [Postnikov2006] and [Fake2020]."])
    result = run_copilot("AI21", "probe-count", {"k": 2, "n": 4}, client=client, logger=logger)
    assert result.text == "Positroid cells are classified in [Postnikov2006] and."
    assert result.citations == ["Postnikov2006"]
    assert result.label is Label.CITED
    assert result.warnings == ["unknown citation removed: Fake2020"]


def test_citations_from_restricts_the_valid_keys(prompt, logger):
    client = mock_client(["See [note-7] and [Postnikov2006]."])
    result = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=client, citations_from=["note-7"], logger=logger
    )
    assert result.citations == ["note-7"]
    assert result.text == "See [note-7] and."
    assert result.label is Label.CITED


def test_unknown_citations_inside_json_are_flagged_not_rewritten(prompt, logger):
    schema = {"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]}
    client = mock_client(['{"source": "[Fake2020]"}'])
    result = run_copilot("AI13", "probe-count", {"k": 2, "n": 4}, client=client, schema=schema, logger=logger)
    assert result.data == {"source": "[Fake2020]"}
    assert result.citations == ["Fake2020"]
    assert result.label is Label.UNVERIFIED
    assert result.warnings == ["unknown citation: Fake2020"]


def test_the_shared_client_is_used_when_none_is_given(prompt, logger):
    result = run_copilot("AI21", "probe-count", {"k": 2, "n": 4}, logger=logger)
    assert result.provider == "mock"
    assert result.text.startswith("[mock] Report the number of positroid cells")
    assert get_client().provider == "mock"


def test_the_default_logger_writes_to_the_default_registry(prompt):
    result = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=mock_client(["33"]), evidence=EVIDENCE
    )
    assert result.warnings == []
    stored = TranscriptLogger().latest_transcripts(1)
    assert stored[0]["feature"] == "AI21" and stored[0]["response_text"] == "33"


def test_the_configuration_can_switch_transcripts_off(prompt):
    config = AIConfig(provider="mock", model="mock-1", base_url="", wire="mock", store_transcripts=False)
    client = ChatClient(config, responder=MockProvider(["33"]))
    run_copilot("AI21", "probe-count", {"k": 2, "n": 4}, client=client, evidence=EVIDENCE)
    assert TranscriptLogger().latest_transcripts() == []


def test_a_transcript_that_cannot_be_stored_is_a_warning_not_an_error(prompt, logger):
    unserialisable = [{"name": "local", "result": object()}]
    client = mock_client(["Done."])
    result = run_copilot(
        "AI21", "probe-count", {"k": 2, "n": 4}, client=client, evidence=unserialisable, logger=logger
    )
    assert result.text == "Done."
    assert result.warnings[-1].startswith("the transcript was not stored:")
    assert logger.latest_transcripts() == []


def test_invalid_calls_are_rejected_before_any_model_request(prompt, logger):
    client = mock_client(["x"])
    with pytest.raises(ValidationError, match="feature id"):
        run_copilot("", "probe-count", {"k": 2, "n": 4}, client=client, logger=logger)
    with pytest.raises(ValidationError, match="unknown prompt"):
        run_copilot("AI21", "no-such-prompt", {}, client=client, logger=logger)
    with pytest.raises(ValidationError, match="missing the variable"):
        run_copilot("AI21", "probe-count", {"k": 2}, client=client, logger=logger)
    with pytest.raises(ValidationError, match="not both"):
        run_copilot(
            "AI21", "probe-count", {"k": 2, "n": 4}, client=client, tools=[], schema=SCHEMA, logger=logger
        )
    assert client.responder.calls == []
    assert logger.latest_transcripts() == []
