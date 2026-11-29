"""Test suggestions: the output parses, imports only three modules, and is never executed."""

from __future__ import annotations

import ast
import fractions

import pytest

from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.test_suggester import (
    SUGGEST_TESTS_PROMPT,
    TEST_MODULES,
    check_suggested_tests,
    suggest_tests,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import count_cells

MODEL_TESTS = """import pytest

from amplituhedron.positroids.enumeration import count_cells


@pytest.mark.parametrize("n", [3, 4, 5])
def test_count_cells_is_symmetric_under_complement(n):
    assert count_cells(1, n) == count_cells(n - 1, n)
"""


def _imported_roots(source: str) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    return roots


def test_the_skeleton_parses_and_imports_only_the_allowed_modules():
    source = suggest_tests(count_cells)
    ast.parse(source)
    assert _imported_roots(source) <= set(TEST_MODULES)
    assert check_suggested_tests(source) == []
    assert "from amplituhedron.positroids.enumeration import count_cells" in source
    assert "count_cells(k: int, n: int) -> int" in source


def test_the_skeleton_covers_shape_invariance_and_round_trip():
    tree = ast.parse(suggest_tests(count_cells))
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert names == [
        "test_count_cells_is_deterministic",
        "test_count_cells_shape",
        "test_count_cells_invariance",
        "test_count_cells_round_trip",
    ]


def test_the_skeleton_says_that_nothing_was_executed_and_makes_no_model_call():
    client = mock_client([])
    source = suggest_tests(count_cells)
    assert "nothing in this file has been executed" in source
    assert client.responder.calls == []


def test_a_class_gets_a_lower_case_test_label():
    source = suggest_tests(AffinePermutation)
    assert "def test_affinepermutation_shape(arguments):" in source
    assert check_suggested_tests(source) == []


def test_valid_model_tests_are_returned_with_a_review_note_and_are_not_executed():
    client = mock_client([f"```python\n{MODEL_TESTS}```"])
    source = suggest_tests(count_cells, client=client)
    assert source.startswith(
        "# Tests suggested by a model for amplituhedron.positroids.enumeration.count_cells."
    )
    assert source.endswith(MODEL_TESTS)
    assert check_suggested_tests(source) == []
    assert SUGGEST_TESTS_PROMPT.name == "suggest-tests"


def test_the_prompt_carries_the_signature_and_the_documentation():
    client = mock_client([MODEL_TESTS])
    suggest_tests(count_cells, client=client)
    messages = client.responder.calls[-1]["messages"]
    text = next(m.content for m in reversed(messages) if m.role == "user")
    assert "amplituhedron.positroids.enumeration.count_cells(k: int, n: int) -> int" in text
    assert (count_cells.__doc__ or "").strip().splitlines()[0] in text


def test_model_tests_with_a_forbidden_import_are_replaced_by_the_skeleton_with_a_warning():
    bad = "import os\n" + MODEL_TESTS
    with pytest.warns(UserWarning, match="import of 'os' is not allowed"):
        source = suggest_tests(count_cells, client=mock_client([bad]))
    assert source == suggest_tests(count_cells)


def test_model_output_without_a_test_function_is_replaced_by_the_skeleton_with_a_warning():
    with pytest.warns(UserWarning, match="no test function"):
        source = suggest_tests(count_cells, client=mock_client(["x = 1"]))
    assert source == suggest_tests(count_cells)


def test_a_syntax_error_is_reported_by_the_check():
    (problem,) = check_suggested_tests("def test_broken(:")
    assert "syntax error" in problem


@pytest.mark.parametrize("target", [42, fractions.Fraction, AffinePermutation.top_cell, lambda x: x])
def test_targets_that_a_test_module_cannot_import_are_refused(target):
    with pytest.raises(ValidationError):
        suggest_tests(target)
