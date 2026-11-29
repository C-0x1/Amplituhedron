"""Mock provider and cassettes: scripts, rules, echo, builders, recording, replay and request hashes."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.messages import (
    ChatResponse,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    assistant,
    system,
    tool_result,
    user,
)
from amplituhedron.ai.mock import (
    MockProvider,
    RecordingClient,
    mock_client,
    record,
    replay,
    request_hash,
    text_reply,
    tool_call_reply,
)

TOOL = ToolSpec("count_cells", "Count cells.", {"type": "object", "properties": {"k": {"type": "integer"}}})
OTHER = ToolSpec("classify", "Classify a matrix.", {"type": "object", "properties": {}})


def test_scripted_replies_in_order_then_exhaustion_error():
    client = mock_client(
        script=["first", text_reply("second"), tool_call_reply("count_cells", {"k": 2, "n": 4})]
    )
    assert client.chat("a") == "first"
    assert client.chat("b") == "second"
    third = client.complete("c", tools=[TOOL])
    assert third.tool_calls == (ToolCall("call_1", "count_cells", {"k": 2, "n": 4}),)
    assert third.stop_reason == "tool_calls" and third.text == ""
    with pytest.raises(ProviderError, match="exhausted") as caught:
        client.chat("d")
    assert caught.value.provider == "mock" and caught.value.retryable is False


def test_an_empty_script_is_exhausted_at_once_even_with_rules():
    client = mock_client(script=[], rules=[(r".*", "never used")])
    with pytest.raises(ProviderError, match="exhausted"):
        client.chat("anything")


def test_rule_matching_uses_the_last_user_message_and_the_first_matching_rule():
    client = mock_client(
        rules=[
            (r"(?i)cells", "33 cells"),
            (r"plabic|cells", "second rule"),
            (r"^\d+$", text_reply("a number")),
        ]
    )
    assert client.chat("How many CELLS are there?") == "33 cells"
    assert client.chat("Draw a plabic graph") == "second rule"
    assert client.chat("12345") == "a number"
    conversation = [user("cells?"), assistant("33 cells"), user("and now something else")]
    assert client.complete(conversation).text == "[mock] and now something else"


def test_default_echo_is_deterministic_and_truncated():
    prompt = "x" * 500
    first, second = mock_client().chat(prompt), mock_client().chat(prompt)
    assert first == second == "[mock] " + "x" * 200
    assert mock_client().chat("short prompt") == "[mock] short prompt"
    assert mock_client().complete([system("no user turn here"), assistant("hm")]).text == "[mock] "


def test_callable_replies_see_the_messages_and_tools():
    def reply(messages, tools):
        return f"{len(messages)} message(s), {len(tools or ())} tool(s)"

    client = mock_client(
        script=[reply, lambda messages, tools: tool_call_reply("count_cells", {"k": 1}, "call_7")]
    )
    assert client.complete([system("s"), user("u")], tools=[TOOL]).text == "2 message(s), 1 tool(s)"
    assert client.complete("again").tool_calls[0].id == "call_7"


def test_calls_are_recorded_on_the_provider():
    provider = MockProvider(rules=[(r"x", "y")])
    provider.complete([user("x")], [TOOL])
    provider.complete([user("z")])
    assert [call["messages"] for call in provider.calls] == [[user("x")], [user("z")]]
    assert [call["tools"] for call in provider.calls] == [[TOOL], []]
    client = mock_client(rules=[(r"x", "y")])
    client.chat("x")
    assert len(client.responder.calls) == 1


def test_mock_answers_carry_provider_model_and_deterministic_usage():
    response = mock_client().complete([system("one two"), user("three four five")])
    assert (response.provider, response.model, response.stop_reason) == ("mock", "mock-1", "stop")
    assert response.usage == Usage(5, 4)
    explicit = ChatResponse("answer", usage=Usage(11, 3), model="custom-model", stop_reason="end_turn")
    kept = mock_client(script=[explicit]).complete("hello")
    assert (kept.usage, kept.model, kept.stop_reason, kept.provider) == (
        Usage(11, 3),
        "custom-model",
        "end_turn",
        "mock",
    )


def test_builders():
    text = text_reply("hello world")
    assert (text.text, text.tool_calls, text.stop_reason, text.provider) == (
        "hello world",
        (),
        "stop",
        "mock",
    )
    call = tool_call_reply("count_cells", {"k": 2})
    assert call.tool_calls == (ToolCall("call_1", "count_cells", {"k": 2}),)
    assert tool_call_reply("f", {}, call_id="call_9").tool_calls[0].id == "call_9"


def test_a_reply_of_the_wrong_type_is_reported():
    with pytest.raises(ProviderError, match="text or a ChatResponse"):
        mock_client(script=[lambda messages, tools: 42]).chat("x")  # type: ignore[list-item,return-value]


def test_mock_client_is_a_chat_client_on_the_mock_wire():
    client = mock_client()
    assert isinstance(client, ChatClient)
    assert (client.provider, client.wire, client.model) == ("mock", "mock", "mock-1")


def test_record_then_replay_reproduces_the_answers_without_the_original_client(tmp_path):
    cassette = tmp_path / "cassettes" / "session.jsonl"
    source = mock_client(
        script=["The answer is 33.", tool_call_reply("count_cells", {"k": 2, "n": 4}, "call_live_1"), "Done."]
    )
    recorder = record(source, cassette)
    assert isinstance(recorder, RecordingClient)
    first_request = [system("Be careful."), user("How many cells?")]
    first = recorder.complete(first_request)
    second = recorder.complete("Use the tool.", tools=[TOOL])
    history = [user("Use the tool."), second.as_message(), tool_result("call_live_1", "33")]
    third = recorder.complete(history, tools=[TOOL])
    assert len(source.responder.calls) == 3

    lines = [json.loads(line) for line in cassette.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert all(set(line) == {"request_hash", "response"} for line in lines)
    assert all("raw" not in line["response"] and line["response"]["continuation"] is None for line in lines)

    player = replay(cassette)
    assert isinstance(player, ChatClient)
    assert player.complete(first_request).text == first.text == "The answer is 33."
    assert player.complete("Use the tool.", tools=[TOOL]).tool_calls == second.tool_calls
    replayed_history = [user("Use the tool."), second.as_message(), tool_result("call_live_1", "33")]
    assert player.complete(replayed_history, tools=[TOOL]).text == third.text == "Done."
    assert len(source.responder.calls) == 3


def test_replay_of_an_unseen_request_raises_provider_error(tmp_path):
    cassette = tmp_path / "one.jsonl"
    record(mock_client(), cassette).chat("recorded question")
    player = replay(cassette)
    assert player.chat("recorded question") == "[mock] recorded question"
    with pytest.raises(ProviderError, match="no answer for this request") as caught:
        player.chat("a different question")
    assert caught.value.retryable is False
    with pytest.raises(ProviderError, match="no answer"):
        player.complete("recorded question", tools=[TOOL])


def test_repeated_requests_replay_in_recorded_order_and_the_last_answer_repeats(tmp_path):
    cassette = tmp_path / "repeat.jsonl"
    recorder = record(mock_client(script=["one", "two"]), cassette)
    recorder.chat("same")
    recorder.chat("same")
    player = replay(cassette)
    assert [player.chat("same") for _ in range(4)] == ["one", "two", "two", "two"]


def test_recording_wrapper_forwards_attributes_and_overrides(tmp_path):
    recorder = record(mock_client(), tmp_path / "c.jsonl")
    assert (recorder.provider, recorder.model) == ("mock", "mock-1")
    assert recorder.complete("hello", max_tokens=5).text == "[mock] hello"
    assert recorder.chat("hello", system="s") == "[mock] hello"


def test_cassettes_are_redacted(tmp_path):
    secret = "sk-proj-Zx9fakeKEY0123456789abcdefQRST"
    cassette = tmp_path / "leak.jsonl"
    record(mock_client(script=[f"your key is {secret}"]), cassette).chat("what is my key?")
    stored = cassette.read_text(encoding="utf-8")
    assert secret not in stored
    assert "your key is ***" in json.loads(stored)["response"]["text"]


def test_unreadable_or_damaged_cassettes_raise_provider_error(tmp_path):
    with pytest.raises(ProviderError, match="cannot read the cassette"):
        replay(tmp_path / "missing.jsonl")
    damaged = tmp_path / "damaged.jsonl"
    damaged.write_text('\n{"request_hash": "abc", "response": {"text": "ok"}}\nnot json\n', encoding="utf-8")
    with pytest.raises(ProviderError, match="line 3"):
        replay(damaged)
    incomplete = tmp_path / "incomplete.jsonl"
    incomplete.write_text('{"response": {"text": "no hash"}}\n', encoding="utf-8")
    with pytest.raises(ProviderError, match="line 1"):
        replay(incomplete)


def test_request_hash_ignores_volatile_call_identifiers():
    def exchange(first_id, second_id):
        calls = [ToolCall(first_id, "count_cells", {"k": 2}), ToolCall(second_id, "count_cells", {"k": 3})]
        return [user("count"), assistant("", calls), tool_result(first_id, "33"), tool_result(second_id, "7")]

    assert request_hash(exchange("call_a", "call_b")) == request_hash(exchange("call_x9", "call_y7"))
    swapped = exchange("call_a", "call_b")
    swapped[2], swapped[3] = tool_result("call_b", "33"), tool_result("call_a", "7")
    assert request_hash(swapped) != request_hash(exchange("call_a", "call_b"))


def test_request_hash_depends_on_content_roles_arguments_and_tools():
    base = request_hash([user("hello")], [TOOL])
    assert len(base) == 64 and base == request_hash([user("hello")], [TOOL])
    assert base != request_hash([user("hello!")], [TOOL])
    assert base != request_hash([system("hello")], [TOOL])
    assert base != request_hash([user("hello")])
    assert base != request_hash([user("hello")], [TOOL, OTHER])
    assert request_hash([user("x")], [TOOL, OTHER]) == request_hash([user("x")], [OTHER, TOOL])
    one = [user("q"), assistant("", [ToolCall("c", "count_cells", {"k": 2})])]
    two = [user("q"), assistant("", [ToolCall("c", "count_cells", {"k": 3})])]
    assert request_hash(one) != request_hash(two)
    assert request_hash([user("q")], None) == request_hash([user("q")], [])
