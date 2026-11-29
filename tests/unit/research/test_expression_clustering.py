"""Expression clustering: structural features, seeded k-means and nearest expressions."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.expression_clustering import (
    FEATURE_NAMES,
    cluster_expressions,
    expression_features,
    nearest_expressions,
)

POLYNOMIALS = ["x**2 + 1", "x**3 - 2*x", "x*y + 3", "2*x**2*y + x"]
RATIONAL = ["1/(x - 1)", "(x + 1)/(x**2 + 1)", "x/(y - x)", "1/(x*y + 2)"]


def test_features_count_operations_degree_and_poles():
    features = expression_features("(x + 1) / (x**2 + 1)")
    assert set(features) == set(FEATURE_NAMES)
    assert features["additions"] == 2
    assert features["divisions"] == 1
    assert features["powers"] == 1
    assert features["variables"] == 1
    assert features["poles"] == 1
    assert features["denominator_degree"] == 2
    assert features["degree"] == 1  # the numerator x + 1


def test_polynomials_have_no_poles_and_no_denominator_degree():
    for text in POLYNOMIALS:
        features = expression_features(text)
        assert features["poles"] == 0
        assert features["denominator_degree"] == 0


def test_negations_and_multiplications_are_counted():
    features = expression_features("-x*y*2")
    assert features["negations"] == 1
    assert features["multiplications"] == 2
    assert features["variables"] == 2


def test_clustering_separates_four_polynomials_from_four_rational_functions():
    exprs = POLYNOMIALS + RATIONAL
    for seed in range(5):
        labels = cluster_expressions(exprs, 2, seed=seed).labels
        assert len(set(labels[:4])) == 1, seed
        assert len(set(labels[4:])) == 1, seed
        assert labels[0] != labels[4], seed


def test_clustering_is_reproducible_and_numbered_by_first_appearance():
    exprs = POLYNOMIALS + RATIONAL
    first = cluster_expressions(exprs, 2, seed=3)
    second = cluster_expressions(exprs, 2, seed=3)
    assert first == second
    assert first.labels[0] == 0
    assert first.inertia >= 0.0
    assert first.iterations >= 1
    assert len(first.centroids) == 2


def test_one_cluster_puts_everything_together():
    result = cluster_expressions(POLYNOMIALS + RATIONAL, 1, seed=0)
    assert set(result.labels) == {0}


def test_clustering_inputs_are_checked():
    with pytest.raises(ValidationError):
        cluster_expressions([], 1)
    with pytest.raises(ValidationError):
        cluster_expressions(["x"], 2)
    with pytest.raises(ValidationError):
        cluster_expressions(["x"], 1, max_iterations=0)


def test_nearest_expressions_prefers_the_same_shape():
    ranked = nearest_expressions("x**2 + 2", POLYNOMIALS + RATIONAL, k=2)
    assert ranked[0][0] == "x**2 + 1"
    assert ranked[0][1] == pytest.approx(0.0)
    assert len(ranked) == 2
    assert ranked[0][1] <= ranked[1][1]


def test_nearest_expressions_input_checks():
    with pytest.raises(ValidationError):
        nearest_expressions("x", [])
    with pytest.raises(ValidationError):
        nearest_expressions("x", ["x"], k=0)


def test_unsupported_expressions_are_refused():
    for text in ["x**y", "x**-1", "x @ y", "f(x)", "x[0]", "1.5*x", "x < 2", "True*x", "2**30 * x"]:
        with pytest.raises(ValidationError):
            expression_features(text)
