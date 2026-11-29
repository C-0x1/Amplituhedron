"""The identity checker: plain identities are checked in exact arithmetic, and a model reads only LaTeX."""

from __future__ import annotations

import json

import pytest
import sympy

from amplituhedron.ai.identity_checker import IDENTITY_PARSE_PROMPT, check_identity, parse_expression
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError

TRUE_IDENTITY = "(x+1)**2 == x**2 + 2*x + 1"


def _last_user_text(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_a_true_plain_identity_is_verified_without_a_model_call():
    client = mock_client([])
    result = check_identity(TRUE_IDENTITY, client=client)
    assert result.label is Label.VERIFIED
    assert result.data["holds"] is True
    assert result.feature == "AI36"
    assert client.responder.calls == []


def test_a_false_identity_returns_a_counterexample_and_is_not_verified():
    result = check_identity("(x+1)**2 == x**2 + 1")
    assert result.label is Label.UNVERIFIED
    assert result.data["holds"] is False
    assert "x" in result.data["counterexample"]
    assert "does not hold" in result.text


def test_a_variable_list_restricts_the_names_that_are_read():
    result = check_identity("x**2 - 1 == (x - 1)*(x + 1)", variables=["x"])
    assert result.label is Label.VERIFIED


def test_a_latex_identity_is_read_by_the_model_and_checked_by_code():
    reading = json.dumps({"lhs": "(x+1)**2", "rhs": "x**2 + 2*x + 1", "variables": ["x"]})
    client = mock_client([reading])
    result = check_identity("$(x+1)^{2} = x^{2} + 2x + 1$", client=client)
    assert result.label is Label.VERIFIED
    assert result.data["holds"] is True
    assert len(client.responder.calls) == 1
    assert "$(x+1)^{2} = x^{2} + 2x + 1$" in _last_user_text(client)
    assert IDENTITY_PARSE_PROMPT.name == "parse-identity"


def test_a_latex_identity_that_the_model_reads_wrongly_is_still_checked_and_can_fail():
    reading = json.dumps({"lhs": "(x+1)**2", "rhs": "x**2 + 1", "variables": ["x"]})
    result = check_identity("$(x+1)^2 = x^2 + 1$", client=mock_client([reading]))
    assert result.label is Label.UNVERIFIED
    assert result.data["holds"] is False


def test_a_latex_reading_that_is_not_an_expression_is_unverified_with_a_warning():
    reading = json.dumps({"lhs": "x +* 1", "rhs": "x", "variables": ["x"]})
    result = check_identity("$x + 1 = x$", client=mock_client([reading]))
    assert result.label is Label.UNVERIFIED
    assert result.warnings
    assert result.data == {"holds": None}


@pytest.mark.parametrize(
    "statement",
    [
        "x + 1",
        "x == y == z",
        "0.5*x == x/2",
        "x**100 == x**100",
        "x/0 == x",
        "x**y == x",
    ],
)
def test_statements_outside_the_allowed_forms_are_unverified_with_a_warning(statement):
    result = check_identity(statement)
    assert result.label is Label.UNVERIFIED
    assert result.warnings
    assert result.data == {"holds": None}


def test_a_variable_outside_the_given_list_is_refused():
    result = check_identity("(x+1)**2 == y", variables=["x"])
    assert result.label is Label.UNVERIFIED
    assert any("'y'" in warning for warning in result.warnings)


def test_a_variable_name_that_is_not_a_name_is_refused():
    result = check_identity("x == x", variables=["1x"])
    assert result.label is Label.UNVERIFIED
    assert any("not a variable name" in warning for warning in result.warnings)


def test_an_empty_statement_is_refused():
    with pytest.raises(ValidationError):
        check_identity("   ")


def test_parse_expression_reads_plain_arithmetic_exactly():
    x, y = sympy.symbols("x y")
    assert parse_expression("(x + 1)**2 / 3 - y") == (x + 1) ** 2 / 3 - y
    assert parse_expression("x", variables=["x"]) == x


@pytest.mark.parametrize(
    ("text", "variables"),
    [("", None), ("x +* 1", None), ("print(x)", None), ("0.5 * x", None), ("x + y", ["x"]), ("x", ["1x"])],
)
def test_parse_expression_refuses_everything_else(text, variables):
    with pytest.raises(ValidationError):
        parse_expression(text, variables)
