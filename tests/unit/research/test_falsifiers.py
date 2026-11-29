"""Falsifiers: supported syntax, bounded evaluation and refusal of anything outside the walker."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.falsifiers import FUNCTION_NAMES, check_falsifier, evaluate_falsifier


def test_falsifier_power_is_bounded():
    with pytest.raises(ValidationError):
        evaluate_falsifier("n ** 100000 > 0", {"n": 1})


def test_cells_outside_range_is_refused():
    with pytest.raises(ValidationError):
        evaluate_falsifier("cells(0, n) == 1", {"n": 3})
    with pytest.raises(ValidationError):
        evaluate_falsifier("cells(1, n) > 0", {"n": 11})


def test_evaluate_falsifier_boolean_and_comparison_logic():
    assert evaluate_falsifier("n > 0 and n < 5", {"n": 3}) is True
    assert evaluate_falsifier("n > 0 and n < 5", {"n": 7}) is False
    assert evaluate_falsifier("n == 1 or n == 2", {"n": 2}) is True
    assert evaluate_falsifier("not (n == 1)", {"n": 2}) is True
    assert evaluate_falsifier("min(n, 4) == 4", {"n": 9}) is True
    assert evaluate_falsifier("abs(-n) == n", {"n": 3}) is True
    assert evaluate_falsifier("0 < n <= 3", {"n": 2}) is True


def test_evaluate_falsifier_rejects_missing_value():
    with pytest.raises(ValidationError):
        evaluate_falsifier("n == m", {"n": 1})


def test_unsupported_falsifier_syntax_is_refused():
    for text in ["__import__('os')", "(1).real", "[n for n in range(3)]", "n is None", "open('x')"]:
        with pytest.raises(ValidationError):
            check_falsifier(text, ["n"])


def test_check_falsifier_reports_unknown_names():
    with pytest.raises(ValidationError):
        check_falsifier("n + m > 0", ["n"])
    check_falsifier("n + m > 0", ["n", "m"])


def test_function_names_are_reserved():
    assert {"cells", "min", "max", "abs"} == set(FUNCTION_NAMES)
