import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.mapping import amplituhedron_map
from amplituhedron.tree.membership import (
    boundary_brackets,
    flip_sequence,
    in_closed_m1,
    in_interior,
    membership_report,
)

Z = moment_curve_data([0, 1, 2, 3, 4], 4)
Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]


def test_reference_point_is_interior():
    assert in_interior(Y, Z, 2) and in_interior([Y[1], Y[0]], Z, 2)
    edges = boundary_brackets(Y, Z, 2)
    assert list(edges) == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]
    assert all(v > 0 for v in edges.values())
    assert edges[(5, 1)] == -bracket(Y, Z, (5, 1)) and len(flip_sequence(Y, Z, 2)) == 4
    assert not in_interior([Z[0], Z[2]], Z, 2)


@pytest.mark.parametrize(
    "n,k,m", [(5, 1, 1), (6, 2, 1), (6, 2, 2), (7, 3, 2), (6, 1, 4), (7, 2, 4), (8, 3, 4)]
)
def test_images_of_positive_points_are_interior(n, k, m):
    data = [moment_curve_data(range(1, n + 1), k + m), random_positive_data(n, k + m, seed=n + k + m)]
    for t, sample in enumerate(sample_many(k, n, 20, seed=100 * n + 10 * k + m)):
        assert in_interior(amplituhedron_map(sample.matrix, data[t % 2]), data[t % 2], m)


def test_polygon_agreement():
    Z6 = moment_curve_data(range(6), 3)
    rng = np.random.default_rng(7)
    inside = 0
    for _ in range(300):
        w = int(rng.integers(1, 4))
        y = [[w, int(rng.integers(-1, 5 * w + 2)), int(rng.integers(-1, 25 * w + 2))]]
        cyclic = [bracket(y, Z6, (i, i % 6 + 1)) for i in range(1, 7)]
        expected = all(v > 0 for v in cyclic) or all(v < 0 for v in cyclic)
        assert in_interior(y, Z6, 2) == expected
        inside += expected
    assert 20 < inside < 280


def test_boundary_bracket_counts_m4():
    Z8 = moment_curve_data(range(8), 6)
    C = sample_many(2, 8, 1, seed=3)[0].matrix
    edges = boundary_brackets(amplituhedron_map(C, Z8), Z8, 4)
    assert len(edges) == 20 and (1, 2, 3, 4) in edges and (2, 3, 8, 1) in edges and (1, 2, 8, 1) not in edges
    assert boundary_brackets([Z[0]], [row[:2] for row in Z], 1) == {}


def test_reports():
    report = membership_report(Y, Z, 2)
    assert report.status is Status.THEOREM and report.value["inside"] and report.value["var"] == 2
    assert "ParisiShermanBennettWilliams2023" in report.provenance.references
    assert report.value["nonpositive_boundary_brackets"] == []
    Z2 = [row[:3] for row in Z]
    m1 = membership_report([[1, 2, 5], [0, 1, 3]], Z2, 1)
    assert m1.status is Status.THEOREM and m1.provenance.references == ("KarpWilliams2019",)
    Z6 = moment_curve_data(range(1, 7), 5)
    m4 = membership_report([[2, 5, 15, 50, 180]], Z6, 4)
    assert m4.status is Status.CONJECTURAL and "conjecture" in m4.provenance.assumptions[0]
    assert m4.value["inside"] == in_interior([[2, 5, 15, 50, 180]], Z6, 4)
    outside = membership_report([Z[0], Z[2]], Z, 2)
    assert not outside.value["inside"] and outside.value["nonpositive_boundary_brackets"]
    for bad in (0, 3, 5):
        with pytest.raises(ValidationError):
            membership_report(Y, Z, bad)


def test_closed_m1():
    Z4 = moment_curve_data(range(4), 2)
    assert in_closed_m1([[1, 0]], Z4) and not in_interior([[1, 0]], Z4, 1)
    assert in_closed_m1([[2, 3]], Z4) and in_interior([[2, 3]], Z4, 1)
    assert not in_closed_m1([[1, -1]], Z4)
