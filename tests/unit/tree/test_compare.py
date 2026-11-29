from fractions import Fraction

import pytest

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.exact_linalg import matmul
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.tree.compare import (
    combinatorial_type,
    compare_configurations,
    cross_ratio_invariants,
    projectively_equivalent,
)
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data


def test_classical_cross_ratio():
    assert cross_ratio_invariants([[1, 0], [1, 1], [1, 2], [1, 3]]) == {(4, 1): Fraction(4, 3)}
    five = cross_ratio_invariants(moment_curve_data(range(5), 2))
    assert set(five) == {(4, 1), (5, 1)} and five[(5, 1)] == Fraction(3, 2)
    assert cross_ratio_invariants(moment_curve_data(range(3), 2)) == {}


def test_number_of_invariants_is_the_dimension_of_the_configuration_space():
    for n, d in [(6, 3), (7, 4), (8, 5)]:
        assert len(cross_ratio_invariants(moment_curve_data(range(n), d))) == (d - 1) * (n - d - 1)


def test_projective_equivalence():
    Z = moment_curve_data(range(1, 8), 4)
    G = [[2, 1, 0, 0], [0, 1, 3, 0], [1, 0, 1, 0], [0, 0, 2, 5]]
    moved = matmul(Z, G)
    assert projectively_equivalent(Z, moved)
    scaled = [[(i + 2) * x for x in row] for i, row in enumerate(moved)]
    assert projectively_equivalent(Z, scaled)
    assert not projectively_equivalent(Z, moment_curve_data([1, 2, 3, 4, 5, 6, 8], 4))
    assert not projectively_equivalent(Z, Z[:6])
    assert not projectively_equivalent(Z, random_positive_data(7, 4, seed=1))
    with pytest.raises(DegeneracyError):
        cross_ratio_invariants([[1, 0], [0, 1], [1, 1], [1, 0]])


def test_combinatorial_type_and_comparison():
    params = AmplituhedronParams(5, 2, 2)
    Z1, Z2 = moment_curve_data(range(1, 6), 4), random_positive_data(5, 4, seed=9)
    kind = combinatorial_type(2, 5, Z1, 2)
    assert len(kind) == 131 and kind == combinatorial_type(2, 5, Z2, 2)
    assert {values: dim for values, dim, _facets in kind}[(3, 4, 5, 6, 7)] == 4
    five_points = compare_configurations(Z1, Z2, params, count=10, seed=1)
    assert five_points["same_combinatorial_type"] and five_points["projectively_equivalent"]
    polygon = AmplituhedronParams(5, 1, 2)
    P1, P2 = moment_curve_data(range(1, 6), 3), random_positive_data(5, 3, seed=9)
    report = compare_configurations(P1, P2, polygon, count=20, seed=1)
    assert report["same_combinatorial_type"] and not report["projectively_equivalent"]
    assert report["hausdorff_distance"] > 0 and report["count"] == 20
    same = compare_configurations(P1, P1, polygon, count=10)
    assert same["hausdorff_distance"] == 0.0 and same["projectively_equivalent"]
