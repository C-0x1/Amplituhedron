"""Structured output: schema validation, JSON extraction and the repair loop."""

from __future__ import annotations

import pytest

from amplituhedron.ai.messages import ChatResponse, Usage, assistant, system, user
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.structured import JsonReply, complete_json, extract_json, request_json, validate_json
from amplituhedron.core.errors import ValidationError

CELL_SCHEMA = {
    "type": "object",
    "properties": {
        "k": {"type": "integer", "minimum": 1},
        "n": {"type": "integer", "maximum": 12},
        "kind": {"enum": ["top", "boundary"]},
        "window": {"type": "array", "items": {"type": "integer"}},
        "note": {"type": ["string", "null"]},
    },
    "required": ["k", "n"],
}


def test_valid_data_has_no_errors():
    data = {"k": 2, "n": 4, "kind": "top", "window": [3, 4, 5, 6], "note": None}
    assert validate_json(data, CELL_SCHEMA) == []


def test_every_violation_is_reported_with_its_path():
    data = {"k": 0, "kind": "inner", "window": [3, "4"], "note": 7, "n": 13}
    assert validate_json(data, CELL_SCHEMA) == [
        "$.k: 0 is less than the minimum 1",
        "$.n: 13 is greater than the maximum 12",
        "$.kind: 'inner' is not one of ['top', 'boundary']",
        "$.window[1]: expected integer, got string",
        "$.note: expected string or null, got integer",
    ]


def test_missing_required_keys_and_wrong_root_type():
    assert validate_json({"k": 2}, CELL_SCHEMA) == ["$: the required key 'n' is missing"]
    assert validate_json([1], CELL_SCHEMA) == ["$: expected object, got array"]


@pytest.mark.parametrize(
    ("value", "kind", "valid"),
    [
        (True, "integer", False),
        (True, "number", False),
        (True, "boolean", True),
        (1, "integer", True),
        (1.5, "integer", False),
        (1.5, "number", True),
        (2, "number", True),
        ("x", "string", True),
        (None, "null", True),
        ({}, "object", True),
        ([], "array", True),
        ([], "object", False),
    ],
)
def test_type_names_follow_json(value, kind, valid):
    assert (validate_json(value, {"type": kind}) == []) is valid


def test_enum_keeps_booleans_apart_from_numbers():
    assert validate_json(True, {"enum": [1, 2]}) == ["$: True is not one of [1, 2]"]
    assert validate_json(1, {"enum": [1, 2]}) == []
    assert validate_json(False, {"enum": [False]}) == []


def test_unsupported_keywords_are_ignored_and_untyped_schemas_accept_anything():
    assert validate_json({"a": 1}, {"additionalProperties": False, "pattern": "x"}) == []
    assert validate_json("anything", {}) == []


def test_bounds_apply_only_to_numbers():
    assert validate_json("text", {"minimum": 3}) == []
    assert validate_json(3, {"minimum": 3, "maximum": 3}) == []


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "matrix"},
        {"type": []},
        {"type": 3},
        {"properties": []},
        {"properties": {"a": "integer"}},
        {"enum": "ab"},
        {"required": "k"},
        {"minimum": "0"},
        {"items": {"type": "tensor"}},
        "not a schema",
    ],
)
def test_malformed_schemas_raise(schema):
    with pytest.raises(ValidationError):
        validate_json({}, schema)


def test_extract_json_reads_a_bare_object():
    assert extract_json('{"k": 2, "n": 4}') == {"k": 2, "n": 4}


def test_extract_json_handles_fenced_json():
    text = 'Here is the result:\n```json\n{"k": 2, "nested": {"n": 4}}\n```\nI hope this helps.'
    assert extract_json(text) == {"k": 2, "nested": {"n": 4}}
    assert extract_json('```\n{"a": [1, 2]}\n```') == {"a": [1, 2]}


def test_extract_json_skips_braces_that_are_not_json_and_respects_strings():
    text = 'The set {1, 2} is not JSON, but {"text": "a } inside", "ok": true} is.'
    assert extract_json(text) == {"text": "a } inside", "ok": True}


def test_extract_json_returns_the_first_of_several_objects():
    assert extract_json('{"first": 1} and then {"second": 2}') == {"first": 1}


@pytest.mark.parametrize("text", ["", "no braces at all", "{broken", "[1, 2, 3]", '{"unterminated": '])
def test_extract_json_raises_when_there_is_no_object(text):
    with pytest.raises(ValidationError, match="does not contain a JSON object"):
        extract_json(text)


def test_extract_json_needs_text():
    with pytest.raises(ValidationError, match="must be a string"):
        extract_json(None)


def test_complete_json_returns_a_valid_first_reply_without_repairs():
    client = mock_client(['{"k": 2, "n": 4}'])
    assert complete_json(client, "Describe Gr(2, 4).", CELL_SCHEMA) == {"k": 2, "n": 4}
    request = client.responder.calls[0]["messages"]
    assert len(request) == 1
    assert request[0].content.startswith("Describe Gr(2, 4).")
    assert "Reply with one JSON object and nothing else" in request[0].content
    assert '"required"' in request[0].content


def test_complete_json_repairs_after_one_invalid_reply():
    client = mock_client(['{"k": "two", "n": 4}', '```json\n{"k": 2, "n": 4}\n```'])
    assert complete_json(client, "Describe Gr(2, 4).", CELL_SCHEMA) == {"k": 2, "n": 4}
    assert len(client.responder.calls) == 2
    repair = client.responder.calls[1]["messages"]
    assert [message.role for message in repair] == ["user", "assistant", "user"]
    assert repair[1].content == '{"k": "two", "n": 4}'
    assert "$.k: expected integer, got string" in repair[2].content


def test_complete_json_fails_after_exhausting_repairs():
    client = mock_client(["not json", '{"k": 0, "n": 4}', '{"n": 4}', '{"k": 2, "n": 4}'])
    with pytest.raises(ValidationError, match="no valid JSON after 3 attempt") as raised:
        complete_json(client, "Describe Gr(2, 4).", CELL_SCHEMA, repairs=2)
    assert "the required key 'k' is missing" in str(raised.value)
    assert len(client.responder.calls) == 3


def test_a_reply_without_json_is_repaired_with_a_clear_message():
    client = mock_client(["I think k is two.", '{"k": 2, "n": 4}'])
    assert complete_json(client, "Describe Gr(2, 4).", CELL_SCHEMA, repairs=1) == {"k": 2, "n": 4}
    assert "does not contain a JSON object" in client.responder.calls[1]["messages"][2].content


def test_zero_repairs_means_one_attempt():
    client = mock_client(["nope", '{"k": 2, "n": 4}'])
    with pytest.raises(ValidationError, match="after 1 attempt"):
        complete_json(client, "Describe Gr(2, 4).", CELL_SCHEMA, repairs=0)
    assert len(client.responder.calls) == 1


def test_request_json_reports_attempts_usage_and_model():
    replies = [ChatResponse("oops", usage=Usage(10, 2)), ChatResponse('{"k": 2, "n": 4}', usage=Usage(30, 8))]
    reply = request_json(mock_client(replies), "Describe Gr(2, 4).", CELL_SCHEMA)
    assert isinstance(reply, JsonReply)
    assert reply.data == {"k": 2, "n": 4}
    assert reply.text == '{"k": 2, "n": 4}'
    assert reply.attempts == 2
    assert reply.usage == Usage(40, 10)
    assert reply.model == "mock-1" and reply.provider == "mock"


def test_the_instruction_is_added_to_the_last_user_message_of_a_conversation():
    client = mock_client(['{"k": 2, "n": 4}'])
    conversation = [system("Be exact."), user("Describe Gr(2, 4).")]
    complete_json(client, conversation, CELL_SCHEMA)
    request = client.responder.calls[0]["messages"]
    assert [message.role for message in request] == ["system", "user"]
    assert request[0].content == "Be exact."
    assert "JSON Schema" in request[1].content
    assert conversation[1].content == "Describe Gr(2, 4)."


def test_the_instruction_becomes_a_new_user_turn_after_an_assistant_turn():
    client = mock_client(['{"k": 2, "n": 4}'])
    complete_json(client, [user("Describe Gr(2, 4)."), assistant("It has 33 cells.")], CELL_SCHEMA)
    request = client.responder.calls[0]["messages"]
    assert [message.role for message in request] == ["user", "assistant", "user"]
    assert request[2].content.startswith("Reply with one JSON object")


def test_invalid_requests_are_rejected_before_any_model_call():
    client = mock_client(['{"k": 2, "n": 4}'])
    with pytest.raises(ValidationError, match="repairs"):
        complete_json(client, "x", CELL_SCHEMA, repairs=-1)
    with pytest.raises(ValidationError, match="unknown type"):
        complete_json(client, "x", {"type": "tensor"})
    with pytest.raises(ValidationError, match="non-empty"):
        complete_json(client, [], CELL_SCHEMA)
    assert client.responder.calls == []


def test_values_that_are_not_json_are_named_by_their_python_type():
    assert validate_json((1, 2), {"type": "array"}) == ["$: expected array, got tuple"]
