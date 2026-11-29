"""Sparse relation discovery: the Plucker relation of Gr(2, 4) is recovered exactly from samples."""

from __future__ import annotations

from fractions import Fraction

import pytest

from amplituhedron.ai.relations import find_linear_relations, monomial_library
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.plucker import plucker_coordinates
from amplituhedron.grassmannian.sampling import sample_positive


@pytest.fixture(scope="module")
def plucker_table() -> dict[str, list[Fraction]]:
    table: dict[str, list[Fraction]] = {}
    for seed in range(60):
        coordinates = plucker_coordinates(sample_positive(2, 4, method="cauchy", seed=seed).matrix)
        for subset, value in coordinates.items():
            table.setdefault(f"p{subset[0]}{subset[1]}", []).append(value)
    return table


def _plucker_relation() -> dict[str, Fraction]:
    return {"p12*p34": Fraction(1), "p13*p24": Fraction(-1), "p14*p23": Fraction(1)}


def test_the_plucker_relation_of_gr_2_4_is_recovered_from_sampled_data(plucker_table):
    result = find_linear_relations(plucker_table, max_terms=3, degree=2)
    terms = [relation["terms"] for relation in result.value]
    assert _plucker_relation() in terms or {k: -v for k, v in _plucker_relation().items()} in terms


def test_the_plucker_relation_is_the_only_relation_among_the_degree_two_monomials(plucker_table):
    result = find_linear_relations(plucker_table, max_terms=3, degree=2)
    assert len(result.value) == 1
    assert result.value[0]["size"] == 3


def test_each_relation_is_verified_on_every_sampled_row(plucker_table):
    result = find_linear_relations(plucker_table, max_terms=3, degree=2)
    assert all(relation["verified_rows"] == 60 for relation in result.value)
    assert result.status is Status.CONJECTURAL
    assert result.provenance.details["rows"] == 60
    assert result.provenance.details["monomials"] == 21
    assert result.provenance.details["warning"] is None


def test_monomial_libraries_are_sorted_with_repetition():
    assert monomial_library(["b", "a"], 2) == [("a", "a"), ("a", "b"), ("b", "b")]
    assert len(monomial_library(["x", "y", "z"], 3)) == 10


def test_identically_zero_monomials_are_reported_as_size_one_relations():
    result = find_linear_relations({"a": [1, 2, 3], "z": [0, 0, 0]}, max_terms=1, degree=2)
    labels = {next(iter(relation["terms"])) for relation in result.value}
    assert labels == {"a*z", "z*z"}
    assert result.provenance.details["zero_monomials"] == ["a*z", "z*z"]


def test_a_small_sample_carries_a_warning_about_spurious_relations():
    result = find_linear_relations({"a": [1, 2, 3], "b": [4, 5, 7]}, max_terms=2, degree=2)
    assert result.provenance.details["warning"] is not None
    assert "spurious" in result.provenance.details["warning"]


def test_proportional_columns_are_counted_as_degenerate_subsets():
    result = find_linear_relations({"a": [1, 2, 3], "b": [2, 4, 6]}, max_terms=3, degree=2)
    assert result.provenance.details["degenerate_subsets"] == 1
    assert all(relation["size"] == 2 for relation in result.value)


def test_coefficients_are_exact_rationals():
    result = find_linear_relations({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8]}, max_terms=2, degree=2)
    relations = {tuple(sorted(relation["terms"].items())) for relation in result.value}
    assert (("a*a", Fraction(1)), ("b*b", Fraction(-1, 4))) in relations
    assert all(isinstance(c, Fraction) for relation in result.value for c in relation["terms"].values())


def test_invalid_tables_and_settings_are_rejected():
    with pytest.raises(ValidationError, match="max_terms"):
        find_linear_relations({"a": [1, 2]}, max_terms=0)
    with pytest.raises(ValidationError, match="no variables"):
        find_linear_relations({})
    with pytest.raises(ValidationError, match="same positive number"):
        find_linear_relations({"a": [1, 2], "b": [1]})
    with pytest.raises(ValidationError, match="same positive number"):
        find_linear_relations({"a": []})


def test_invalid_monomial_requests_are_rejected():
    with pytest.raises(ValidationError, match="degree must be at least 1"):
        monomial_library(["a"], 0)
    with pytest.raises(ValidationError, match="at least one variable"):
        monomial_library([], 2)
