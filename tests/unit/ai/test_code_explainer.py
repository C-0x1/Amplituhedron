"""Code explanations: facts read from the function itself, and explanations that cite only those facts."""

from __future__ import annotations

import pytest

from amplituhedron.ai.code_explainer import EXPLAIN_FUNCTION_PROMPT, explain_function, mathematics_of
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.core.errors import ValidationError
from amplituhedron.numerical.sym2num import verify_identity
from amplituhedron.positroids.enumeration import count_cells
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.research.theorems import get_statement


def _documented(x: int, y: int = 2) -> int:
    """Add two integers.

    The second paragraph is not part of the summary.

    Parameters
    ----------
    x
        The first integer.
    y
        The second integer.

    Returns
    -------
    int
        The sum.

    Notes
    -----
    The idea goes back to Postnikov2006, and NoSuchKey1999 is not a reference.
    """
    return x + y


def test_the_statements_that_name_the_function_are_found_with_their_references():
    facts = mathematics_of(cell_of)
    statement = get_statement("def.positroid-cell")
    assert facts["function"] == "amplituhedron.positroids.from_matrix.cell_of"
    assert facts["statements"] == [
        {
            "id": statement.id,
            "kind": statement.kind,
            "name": statement.name,
            "statement": statement.statement,
            "status": statement.status,
        }
    ]
    assert "Postnikov2006" in facts["references"]


def test_the_signature_summary_and_sections_come_from_the_function():
    facts = mathematics_of(_documented)
    assert facts["signature"] == "(x: int, y: int = 2) -> int"
    assert facts["summary"] == "Add two integers."
    assert facts["sections"] == ["Parameters", "Returns", "Notes"]
    assert facts["references"] == ["Postnikov2006"]
    assert facts["statements"] == []


def test_the_declared_status_is_read_from_the_source():
    assert mathematics_of(verify_identity)["status"] == ["exact", "numeric"]
    assert mathematics_of(count_cells)["status"] == []


def test_a_builtin_without_source_or_signature_still_has_facts():
    facts = mathematics_of(dict)
    assert facts["function"] == "builtins.dict"
    assert facts["signature"] == "(...)"
    assert facts["status"] == []


def test_without_a_client_the_explanation_is_a_fixed_rendering_of_the_facts():
    result = explain_function(cell_of)
    assert result.text.splitlines()[0].startswith("- function: amplituhedron.positroids.from_matrix.cell_of(")
    assert "- implements [def.positroid-cell] (definition, theorem): Positroid cell" in result.text
    assert "- references: [Postnikov2006]" in result.text
    assert result.citations == ["Postnikov2006", "def.positroid-cell"]
    assert result.label is Label.VERIFIED
    assert result.feature == "AI49"
    assert result.evidence[0]["name"] == "mathematics_of"
    assert result.data["function"] == "amplituhedron.positroids.from_matrix.cell_of"


def test_a_function_without_a_declared_status_says_so():
    assert "- result status: none declared in the source" in explain_function(count_cells).text
    assert "- result status: exact, numeric" in explain_function(verify_identity).text


def test_with_a_client_the_facts_are_in_the_prompt_and_only_known_keys_are_cited():
    reply = "It returns the positroid cell of a matrix [Postnikov2006], see also [Invented2020]."
    client = mock_client([reply])
    result = explain_function(cell_of, client=client)
    messages = client.responder.calls[-1]["messages"]
    text = next(m.content for m in reversed(messages) if m.role == "user")
    assert "- implements [def.positroid-cell]" in text
    assert "Postnikov2006" in result.citations
    assert "Invented2020" not in result.citations
    assert result.feature == "AI49"
    assert EXPLAIN_FUNCTION_PROMPT.name == "explain-function"


def test_a_model_explanation_with_an_invented_number_is_not_verified():
    result = explain_function(cell_of, client=mock_client(["It was proved in 1873 for 4096 cells."]))
    assert result.label is Label.UNVERIFIED


@pytest.mark.parametrize("function", [mathematics_of, explain_function])
def test_something_that_is_not_callable_is_refused(function):
    with pytest.raises(ValidationError):
        function(42)
