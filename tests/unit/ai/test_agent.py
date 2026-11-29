"""Agent loop: tool calls, error results, step limit, events, continuation and usage."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.agent import STOP_REASONS, AgentRun, run_agent
from amplituhedron.ai.messages import ChatResponse, ToolCall, Usage, system, user
from amplituhedron.ai.mock import mock_client, text_reply, tool_call_reply
from amplituhedron.ai.toolkit import tool, tool_specs, unregister_tool
from amplituhedron.core.errors import ValidationError

QUESTION = "How many positroid cells does Gr(2, 4) have?"


@pytest.fixture
def failing_tool():
    """A registered tool whose function raises."""

    @tool(name="probe_always_fails")
    def probe_always_fails(x: int) -> int:
        """Fail on every input.

        Parameters
        ----------
        x
            Ignored.
        """
        raise ZeroDivisionError("division by zero in the probe")

    yield "probe_always_fails"
    unregister_tool("probe_always_fails")


def test_agent_calls_count_cells_then_answers():
    client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "33"])
    run = run_agent(client, QUESTION, tools=["count_cells"])
    assert isinstance(run, AgentRun)
    assert run.final_text == "33"
    assert run.steps == 2
    assert run.stopped_reason == "completed"
    assert run.completed
    assert run.tool_events == [
        {
            "name": "count_cells",
            "arguments": {"k": 2, "n": 4},
            "result": {"ok": True, "result": 33, "status": "exact", "tool": "count_cells"},
        }
    ]
    assert run.model == "mock-1" and run.provider == "mock"


def test_conversation_contains_the_assistant_turn_and_the_tool_result():
    client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}, call_id="abc"), "33"])
    run = run_agent(client, [system("Be exact."), user(QUESTION)], tools=["count_cells"])
    roles = [message.role for message in run.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    tool_message = run.messages[3]
    assert tool_message.tool_call_id == "abc"
    assert json.loads(tool_message.content)["result"] == 33
    second_request = client.responder.calls[1]["messages"]
    assert [message.role for message in second_request] == ["system", "user", "assistant", "tool"]


def test_only_the_offered_tools_are_sent_and_none_offers_all():
    client = mock_client(["plain"])
    run_agent(client, QUESTION, tools=["count_cells"])
    assert [spec.name for spec in client.responder.calls[0]["tools"]] == ["count_cells"]
    everything = mock_client(["plain"])
    run_agent(everything, QUESTION)
    assert len(everything.responder.calls[0]["tools"]) == len(tool_specs()) >= 20
    nothing = mock_client(["plain"])
    assert run_agent(nothing, QUESTION, tools=[]).final_text == "plain"
    assert nothing.responder.calls[0]["tools"] == []


def test_tool_specifications_are_accepted_next_to_names():
    spec = tool_specs(["count_cells"])[0]
    client = mock_client([tool_call_reply("count_cells", {"k": 1, "n": 3}), "7"])
    run = run_agent(client, QUESTION, tools=[spec, "cell_info"])
    assert run.tool_events[0]["result"]["result"] == 7


def test_a_tool_that_raises_yields_an_error_result_and_the_loop_continues(failing_tool):
    client = mock_client(
        [
            tool_call_reply(failing_tool, {"x": 1}),
            tool_call_reply("count_cells", {"k": 2, "n": 4}, call_id="call_2"),
            "33",
        ]
    )
    run = run_agent(client, QUESTION, tools=[failing_tool, "count_cells"])
    assert run.steps == 3
    assert run.final_text == "33"
    first, second = run.tool_events
    assert first["result"]["ok"] is False
    assert first["result"]["error"] == "ZeroDivisionError"
    assert second["result"]["result"] == 33
    assert "ZeroDivisionError" in run.messages[2].content


def test_invalid_arguments_are_reported_to_the_model_not_raised():
    client = mock_client([tool_call_reply("count_cells", {"k": "two"}), "I could not compute it."])
    run = run_agent(client, QUESTION, tools=["count_cells"])
    assert run.tool_events[0]["result"]["ok"] is False
    assert run.tool_events[0]["result"]["error"] == "ValidationError"
    assert run.stopped_reason == "completed"


def test_a_tool_that_was_not_offered_is_not_run():
    client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "done"])
    run = run_agent(client, QUESTION, tools=["cell_info"])
    result = run.tool_events[0]["result"]
    assert result["ok"] is False
    assert "was not offered" in result["message"]


def test_several_tool_calls_in_one_answer_are_all_executed():
    calls = (
        ToolCall("a", "count_cells", {"k": 1, "n": 3}),
        ToolCall("b", "count_cells", {"k": 2, "n": 4}),
    )
    client = mock_client([ChatResponse("", tool_calls=calls), "7 and 33"])
    run = run_agent(client, QUESTION, tools=["count_cells"])
    assert [event["result"]["result"] for event in run.tool_events] == [7, 33]
    assert [message.tool_call_id for message in run.messages if message.role == "tool"] == ["a", "b"]


def test_max_steps_reached_sets_the_stopped_reason():
    script = [tool_call_reply("count_cells", {"k": 2, "n": 4}, call_id=f"c{i}") for i in range(5)]
    client = mock_client(script)
    run = run_agent(client, QUESTION, tools=["count_cells"], max_steps=3)
    assert run.stopped_reason == "max_steps"
    assert run.stopped_reason in STOP_REASONS
    assert not run.completed
    assert run.steps == 3
    assert len(run.tool_events) == 3
    assert run.final_text == ""
    assert len(client.responder.calls) == 3


def test_a_truncated_final_answer_is_reported_as_length():
    client = mock_client([ChatResponse("The answer is", stop_reason="length")])
    run = run_agent(client, QUESTION, tools=[])
    assert run.stopped_reason == "length"
    assert run.final_text == "The answer is"


def test_usage_is_summed_over_the_steps():
    first = ChatResponse("", tool_calls=(ToolCall("a", "count_cells", {"k": 2, "n": 4}),), usage=Usage(10, 5))
    client = mock_client([first, ChatResponse("33", usage=Usage(20, 1))])
    run = run_agent(client, QUESTION, tools=["count_cells"])
    assert run.usage == Usage(30, 6)


def test_events_are_reported_in_order():
    events = []
    client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "33"])
    run_agent(client, QUESTION, tools=["count_cells"], on_event=events.append)
    assert [(event["type"], event["step"]) for event in events] == [("model", 1), ("tool", 1), ("model", 2)]
    assert events[0]["tool_calls"][0]["name"] == "count_cells"
    assert events[1]["result"]["result"] == 33
    assert events[2]["text"] == "33"


def test_the_continuation_of_each_answer_is_passed_to_the_next_request():
    seen = []

    class Recorder:
        def __init__(self):
            self.replies = [
                ChatResponse(
                    "",
                    tool_calls=(ToolCall("a", "count_cells", {"k": 2, "n": 4}),),
                    continuation={"previous_response_id": "resp_1"},
                ),
                text_reply("33"),
            ]

        def complete(self, messages, tools=None, continuation=None, **overrides):
            seen.append(continuation)
            return self.replies.pop(0)

        def chat(self, prompt, system=None):
            return ""

    run = run_agent(Recorder(), QUESTION, tools=["count_cells"])
    assert seen == [None, {"previous_response_id": "resp_1"}]
    assert run.final_text == "33"


def test_the_callers_message_list_is_not_modified():
    conversation = [user(QUESTION)]
    client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "33"])
    run = run_agent(client, conversation, tools=["count_cells"])
    assert len(conversation) == 1
    assert len(run.messages) == 4


@pytest.mark.parametrize("steps", [0, -1, True, 2.5])
def test_max_steps_must_be_a_positive_integer(steps):
    with pytest.raises(ValidationError, match="max_steps"):
        run_agent(mock_client(["x"]), QUESTION, max_steps=steps)


def test_invalid_tools_and_messages_are_rejected():
    client = mock_client(["x"])
    with pytest.raises(ValidationError, match="unknown tool"):
        run_agent(client, QUESTION, tools=["no_such_tool_here"])
    with pytest.raises(ValidationError, match="not one string"):
        run_agent(client, QUESTION, tools="count_cells")
    with pytest.raises(ValidationError, match="name or a ToolSpec"):
        run_agent(client, QUESTION, tools=[42])
    with pytest.raises(ValidationError, match="offered twice"):
        run_agent(client, QUESTION, tools=["count_cells", "count_cells"])
    with pytest.raises(ValidationError, match="non-empty"):
        run_agent(client, [])
    assert client.responder.calls == []
