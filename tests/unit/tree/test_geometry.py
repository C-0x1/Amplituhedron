import numpy as np

from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.geometry import (
    affine_dimension,
    degeneracy_report,
    is_generic,
    point_cloud_rank,
    projective_dimension,
)


def test_exact_dimensions():
    assert affine_dimension([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]) == 2
    assert affine_dimension([[1, 2, 3]]) == 0 and affine_dimension([[0, 0], [1, 1], [2, 2]]) == 1
    assert projective_dimension(moment_curve_data(range(6), 3)) == 2
    assert projective_dimension([[1, 2], [2, 4]]) == 0


def test_point_cloud_rank():
    rng = np.random.default_rng(0)
    plane = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 5))
    out = point_cloud_rank(plane)
    assert out["rank"] == 2 and out["gap"] > 1e6 and len(out["singular_values"]) == 5
    assert point_cloud_rank(plane + 3.0, center=True)["rank"] == 2
    assert point_cloud_rank(plane + 3.0)["rank"] == 3
    assert point_cloud_rank(np.eye(3))["gap"] == float("inf")
    assert point_cloud_rank(np.zeros((2, 2)))["rank"] == 0
    assert point_cloud_rank(plane, tol=1e9)["rank"] == 0


def test_degeneracy():
    Z = moment_curve_data(range(5), 4)
    C = sample_positive(2, 5, seed=1).matrix
    assert is_generic(C, Z)
    report = degeneracy_report([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], Z)
    assert report.status is Status.EXACT and report.value["rank_Y"] == 2
    assert (1, 2) in report.value["vanishing_minors"] and (1, 2) in report.value["vanishing_brackets"]
    assert not is_generic([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], Z)
    assert not is_generic([[1, 1, 1, 1, 1], [2, 2, 2, 2, 2]], Z)
