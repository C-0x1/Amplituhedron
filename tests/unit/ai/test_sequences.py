"""Closed-form guessing for integer sequences: the spec cases, the families and the error paths."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy

from amplituhedron.ai.sequences import MIN_TERMS, extend, guess_closed_form
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status

n = sympy.Symbol("n")


def _same_function(expression, target) -> bool:
    return sympy.simplify(expression - target) == 0


def test_powers_of_two_minus_one_are_guessed_and_predict_127():
    result = guess_closed_form([3, 7, 15, 31, 63])
    assert result.value["family"] == "exponential"
    assert _same_function(result.value["expression"], 2 ** (n + 1) - 1)
    assert extend([3, 7, 15, 31, 63], result.value["expression"], 1).value == [Fraction(127)]


def test_squares_are_guessed_as_a_quadratic_polynomial():
    result = guess_closed_form([1, 4, 9, 16, 25])
    assert result.value["family"] == "polynomial"
    assert result.value["parameters"] == {"degree": "2"}
    assert _same_function(result.value["expression"], n**2)


def test_every_guess_is_labelled_conjectural_and_reports_its_held_out_terms():
    result = guess_closed_form([1, 4, 9, 16, 25])
    assert result.status is Status.CONJECTURAL
    assert result.provenance.status is Status.CONJECTURAL
    assert result.value["held_out"] == ["16", "25"]
    assert result.value["checked_terms"] == 5 - 3


def test_factorials_come_from_the_built_in_table():
    result = guess_closed_form([1, 2, 6, 24, 120])
    assert result.value["family"] == "table"
    assert result.value["parameters"] == {"entry": "factorial"}
    assert extend([1, 2, 6, 24, 120], result.value["expression"], 1).value == [Fraction(720)]


def test_fibonacci_numbers_are_recognised_and_extended_exactly():
    result = guess_closed_form([1, 1, 2, 3, 5, 8])
    assert result.value["parameters"] == {"entry": "fibonacci"}
    assert extend([1, 1, 2, 3, 5, 8], result.value["expression"], 2).value == [Fraction(13), Fraction(21)]


def test_catalan_numbers_are_recognised_from_start_zero():
    values = [1, 1, 2, 5, 14, 42]
    result = guess_closed_form(values, start=0)
    assert result.value["parameters"] == {"entry": "catalan"}
    assert extend(values, result.value["expression"], 1, start=0).value == [Fraction(132)]


def test_central_binomial_family_is_matched_with_a_scale():
    values = [2 * sympy.binomial(2 * k, k) for k in range(1, 7)]
    result = guess_closed_form([int(v) for v in values])
    assert result.value["family"] == "binomial"
    assert result.value["parameters"]["family"] == "binomial(2n, n)"
    assert result.value["parameters"]["scale"] == "2"


def test_n_times_two_to_the_n_is_a_table_entry():
    values = [k * 2**k for k in range(1, 7)]
    result = guess_closed_form(values)
    assert result.value["parameters"] == {"entry": "n*2**n"}


def test_sequences_without_a_matching_family_report_no_formula():
    result = guess_closed_form([2, 3, 5, 7, 11, 13, 17])
    assert result.value["family"] is None
    assert result.value["expression"] is None
    assert result.value["expression_text"] is None
    assert result.value["parameters"] == {}
    assert result.value["free_parameters"] == 0


def test_a_rational_ratio_is_accepted_by_the_exponential_family():
    values = [Fraction(3, 2) ** k + 1 for k in range(1, 7)]
    result = guess_closed_form(values)
    assert result.value["family"] == "exponential"
    assert result.value["parameters"]["ratio"] == "3/2"


def test_too_few_terms_are_rejected():
    with pytest.raises(ValidationError, match="at least"):
        guess_closed_form([1, 2, 3, 4][: MIN_TERMS - 1])


def test_a_negative_start_is_rejected():
    with pytest.raises(ValidationError, match="start"):
        guess_closed_form([1, 4, 9, 16, 25], start=-1)


def test_boolean_start_is_rejected():
    with pytest.raises(ValidationError, match="start"):
        guess_closed_form([1, 4, 9, 16, 25], start=True)


def test_extend_accepts_strings_and_guess_dictionaries():
    assert extend([1, 4, 9], "n**2", 2).value == [Fraction(16), Fraction(25)]
    guess = guess_closed_form([1, 4, 9, 16, 25]).value
    assert extend([1, 4, 9, 16, 25], guess, 1).value == [Fraction(36)]


def test_extend_with_zero_count_returns_an_empty_list():
    assert extend([1, 4, 9], "n**2", 0).value == []


def test_extend_rejects_a_negative_count():
    with pytest.raises(ValidationError, match="non-negative"):
        extend([1, 4, 9], "n**2", -1)


def test_extend_rejects_a_guess_without_a_formula():
    empty = guess_closed_form([2, 3, 5, 7, 11, 13, 17]).value
    with pytest.raises(ValidationError, match="contains no formula"):
        extend([2, 3, 5, 7, 11, 13, 17], empty, 1)


def test_extend_rejects_an_irrational_prediction():
    with pytest.raises(ValidationError, match="rational"):
        extend([1, 4, 9], "sqrt(n + 1)", 1)


def test_extend_rejects_unsupported_formula_types():
    with pytest.raises(ValidationError, match="formula must be"):
        extend([1, 4, 9], 42, 1)
