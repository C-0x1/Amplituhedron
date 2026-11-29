"""Pattern discovery: polynomial fits, binomial-type families, known tables and sequence summaries."""

from __future__ import annotations

from fractions import Fraction

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.research import patterns
from amplituhedron.research.patterns import (
    Polynomial,
    describe_sequence,
    difference_table,
    fit_binomial_pattern,
    fit_polynomial,
    known_sequence,
)
from amplituhedron.research.references import get_reference


def test_fit_polynomial_recovers_n_squared_and_predicts_49():
    result = fit_polynomial([1, 4, 9, 16, 25, 36])
    poly = result.value
    assert isinstance(poly, Polynomial)
    assert poly.expression == "n**2"
    assert poly.degree == 2
    assert poly.predict(7) == 49
    assert result.status is Status.CONJECTURAL


def test_fit_polynomial_returns_none_when_no_low_degree_fit_is_verified():
    assert fit_polynomial([3, 7, 15, 31]).value is None


def test_fit_polynomial_degree_limits_are_checked():
    with pytest.raises(ValidationError):
        fit_polynomial([1, 4, 9, 16], max_degree=2)
    with pytest.raises(ValidationError):
        fit_polynomial([1, 4, 9, 16], max_degree=-1)


def test_polynomial_expression_formats_signs_and_fractions():
    assert Polynomial((Fraction(-1), Fraction(0), Fraction(2))).expression == "2*n**2 - 1"
    assert Polynomial((Fraction(0), Fraction(-1))).expression == "-n"
    assert Polynomial((Fraction(0), Fraction(1, 2))).expression == "(1/2)*n"
    assert Polynomial((Fraction(3), Fraction(1))).expression == "n + 3"
    assert Polynomial((Fraction(0),)).expression == "0"
    assert Polynomial((Fraction(0),)).degree == 0


def test_difference_table_rows_end_at_one_value():
    rows = difference_table([1, 4, 9, 16])
    assert [[int(v) for v in row] for row in rows] == [[1, 4, 9, 16], [3, 5, 7], [2, 2], [0]]


def test_describe_sequence_recognises_power_of_two_minus_one_pattern():
    described = describe_sequence([3, 7, 15, 31])
    assert described.value["pattern"]["description"] == "2**(n + 1) - 1"
    assert described.value["pattern"]["family"] == "power-of-two"
    assert described.value["polynomial"] is None
    assert described.status is Status.CONJECTURAL
    assert "evidence, not proof" in described.value["summary"]


def test_describe_sequence_reports_polynomial_and_table_entry_for_squares():
    described = describe_sequence([1, 4, 9, 16, 25, 36])
    assert described.value["polynomial"] == {"expression": "n**2", "degree": 2}
    assert described.value["known"]["name"] == "squares"
    assert described.status is Status.CONJECTURAL


def test_binomial_family_matches_triangular_numbers():
    result = fit_binomial_pattern([1, 3, 6, 10, 15])
    assert result.value["family"] == "binomial"
    assert result.value["description"] == "C(n + 1, 2)"


def test_catalan_numbers_are_recognised_and_named():
    assert fit_binomial_pattern([1, 2, 5, 14, 42]).value["description"] == "Catalan(n)"
    assert known_sequence([1, 2, 5, 14, 42])["name"] == "Catalan numbers"


def test_binomial_fit_lists_alternatives_when_several_families_agree():
    result = fit_binomial_pattern([1, 1, 1, 1])
    assert result.value is not None
    assert result.value["alternatives"]


def test_binomial_fit_returns_none_for_primes():
    assert fit_binomial_pattern([2, 3, 5, 7, 11]).value is None


def test_known_sequence_references_are_in_the_database():
    entry = known_sequence([1, 3, 7, 15])
    assert entry["name"] == "powers of two minus one"
    for key in entry["references"]:
        assert get_reference(key).key == key


def test_known_sequence_returns_none_for_unlisted_terms():
    assert known_sequence([2, 3, 5, 7]) is None


def test_describe_sequence_is_theorem_only_when_the_table_names_a_catalogued_theorem(monkeypatch):
    identity = lambda n: n  # noqa: E731 - a stand-in table entry for the test
    monkeypatch.setattr(patterns, "_KNOWN", (("identity test", identity, (), "thm.dimension"),))
    assert describe_sequence([1, 2, 3, 4]).status is Status.THEOREM
    monkeypatch.setattr(patterns, "_KNOWN", (("identity test", identity, (), "conj.positive-form"),))
    assert describe_sequence([1, 2, 3, 4]).status is Status.CONJECTURAL


def test_short_or_non_integer_sequences_are_refused():
    with pytest.raises(ValidationError):
        fit_polynomial([1, 2, 3])
    with pytest.raises(ValidationError):
        describe_sequence([1.0, 2, 3, 4])
    with pytest.raises(ValidationError):
        fit_binomial_pattern([True, 2, 3, 4])
