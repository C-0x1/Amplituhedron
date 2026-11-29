"""Diagnosis: remedies depend only on the exception class, and the install extra comes from the message."""

from __future__ import annotations

import pytest

from amplituhedron.ai.diagnose import DIAGNOSE_PROMPT, diagnose_exception, remedy_table
from amplituhedron.ai.labels import Label
from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.usage import BudgetExceeded
from amplituhedron.core.errors import (
    DegeneracyError,
    DimensionError,
    OptionalDependencyError,
    PositivityError,
    PrecisionError,
    ValidationError,
)


def test_the_table_covers_the_listed_classes():
    assert set(remedy_table()) == {
        "ValidationError",
        "DimensionError",
        "PositivityError",
        "DegeneracyError",
        "PrecisionError",
        "OptionalDependencyError",
        "ProviderError",
        "BudgetExceeded",
    }


def test_an_optional_dependency_error_suggests_the_pip_extra_named_in_its_message():
    message = "'jax' is required for this feature; install it with: pip install 'amplituhedron[accel]'"
    result = diagnose_exception(OptionalDependencyError(message))
    assert "pip install 'amplituhedron[accel]'" in result.text
    assert result.data["class"] == "OptionalDependencyError"
    assert result.label is Label.UNVERIFIED


def test_an_optional_dependency_error_without_an_extra_in_its_message_names_all():
    result = diagnose_exception(OptionalDependencyError("jax is missing"))
    assert "pip install 'amplituhedron[all]'" in result.text


def test_a_subclass_follows_its_parent_remedy_when_it_has_none():
    result = diagnose_exception(DimensionError("a 2 x 3 matrix is needed"))
    assert result.data["class"] == "DimensionError"
    assert "k x n matrix" in result.text


@pytest.mark.parametrize(
    ("exc", "phrase"),
    [
        (DegeneracyError("singular"), "exact mode"),
        (PrecisionError("too little"), "precision_digits"),
        (BudgetExceeded("spent"), "budget_tokens"),
        (PositivityError("sign"), "classify"),
        (ValidationError("bad"), "documentation"),
    ],
)
def test_each_listed_class_has_a_remedy_that_names_its_fix(exc, phrase):
    assert phrase in diagnose_exception(exc).text


def test_a_retryable_provider_failure_says_so_and_a_refusal_does_not():
    assert "retryable" in diagnose_exception(ProviderError(429, "rate limited")).text
    assert "retryable" not in diagnose_exception(ProviderError(401, "bad key")).text


def test_an_unlisted_exception_gets_the_generic_remedy():
    result = diagnose_exception(KeyError("x"))
    assert result.data["class"] == "KeyError"
    assert "traceback" in result.text


def test_a_model_phrases_the_remedy_but_the_data_keeps_the_deterministic_one():
    client = mock_client(["Install the accel group with the command shown."])
    result = diagnose_exception(OptionalDependencyError("pip install 'amplituhedron[accel]'"), client=client)
    assert result.text == "Install the accel group with the command shown."
    assert "pip install 'amplituhedron[accel]'" in result.data["remedy"]
    assert len(client.responder.calls) == 1
    assert DIAGNOSE_PROMPT.name == "diagnose-error"


def test_something_that_is_not_an_exception_is_refused():
    with pytest.raises(ValidationError):
        diagnose_exception("not an error")  # type: ignore[arg-type]
