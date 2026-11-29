from fractions import Fraction

import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.numerical.crossval import (
    cross_validate,
    methods,
    register_method,
    unregister_method,
)
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.from_matrix import cell_of


def seeded_integer_matrix(size, seed):
    rng = np.random.default_rng(seed)
    return [[int(v) for v in row] for row in rng.integers(-9, 10, size=(size, size))]


def test_determinant_methods_agree_on_integer_matrix():
    M = seeded_integer_matrix(5, seed=7)
    report = cross_validate("det", M)
    assert report.value["agree"] is True
    assert report.value["disagreements"] == []
    exact = exact_det(M)
    assert abs(float(report.value["values"]["numpy"]) - float(exact)) <= 1e-9 * max(1.0, abs(float(exact)))
    assert report.value["values"]["bareiss"] == exact
    assert report.status.value == "numeric"


def test_cell_dimension_methods_agree():
    cell = cell_of([[1, 1, 1, 1], [0, 1, 2, 3]])
    report = cross_validate("cell_dimension", cell)
    assert report.value["agree"] is True
    assert set(report.value["values"]) == {"length", "le_diagram", "rank_conditions", "jacobian"}


def test_cell_of_matrix_routes_agree():
    assert cross_validate("cell_of_matrix", [[1, 1, 1, 1], [0, 1, 2, 3]]).value["agree"] is True


def test_exact_methods_only_give_exact_status():
    report = cross_validate("cell_of_matrix", [[1, 1, 1, 1], [0, 1, 2, 3]])
    assert report.status.value == "exact"


def test_canonical_function_skips_references_beyond_the_vertex_count():
    Z = [[1, t, t * t] for t in range(1, 6)]
    report = cross_validate("canonical_function_k1", [15, 40, 130], Z)
    assert "fan_ref_6" not in report.value["values"]
    assert "fan_auto" in report.value["values"]


def test_boundary_methods_agree_on_a_grassmannian_cell():
    cells = enumerate_cells(2, 4)
    report = cross_validate("boundaries", (2, 5, 4, 7), cells)
    assert report.value["agree"] is True


def test_wrong_method_is_reported_as_disagreement_and_named():
    register_method("det", "wrong_constant", lambda M: Fraction(0))
    try:
        report = cross_validate("det", seeded_integer_matrix(3, seed=2))
    finally:
        unregister_method("det", "wrong_constant")
    assert report.value["agree"] is False
    assert ("exact_fraction", "wrong_constant") in report.value["disagreements"]
    assert "wrong_constant" not in methods("det")


def test_failing_method_is_recorded_and_breaks_agreement():
    def broken(M):
        raise ValidationError("this method cannot handle the input")

    register_method("det", "broken_method", broken)
    try:
        report = cross_validate("det", [[1, 2], [3, 4]])
    finally:
        unregister_method("det", "broken_method")
    assert "broken_method" in report.value["failures"]
    assert report.value["agree"] is False


def test_registry_validation_errors():
    with pytest.raises(ValidationError):
        register_method("det", "bareiss", lambda M: 0)
    with pytest.raises(ValidationError):
        methods("no-such-task")
    with pytest.raises(ValidationError):
        cross_validate("no-such-task", [[1]])
    with pytest.raises(ValidationError):
        unregister_method("det", "never-registered")


def test_custom_comparison_function_is_used():
    report = cross_validate("det", [[2, 0], [0, 3]], compare=lambda a, b: True)
    assert report.value["agree"] is True
