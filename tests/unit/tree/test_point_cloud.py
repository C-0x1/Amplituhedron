import numpy as np
import pytest

from amplituhedron.core.errors import DimensionError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.grassmannian.positivity import is_totally_positive
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.tree.external_data import moment_curve_data, standard_data
from amplituhedron.tree.facets import vanishing_facets
from amplituhedron.tree.membership import in_interior
from amplituhedron.tree.point_cloud import boundary_samples, cloud_summary, sample_images

PARAMS = AmplituhedronParams(6, 2, 2)
Z = standard_data(PARAMS)


def test_sample_images_are_reproducible_and_interior():
    cloud = sample_images(PARAMS, Z, 12, seed=5)
    again = sample_images(PARAMS, Z, 12, seed=5)
    assert cloud["C"].shape == (12, 2, 6) and cloud["Y"].shape == (12, 2, 4)
    assert cloud["coords"].shape == (12, 4)
    assert np.array_equal(cloud["coords"], again["coords"]) and cloud["seeds"] == again["seeds"]
    assert len(set(cloud["seeds"])) == 12 and cloud["exact_Y"] == again["exact_Y"]
    assert not np.array_equal(cloud["coords"], sample_images(PARAMS, Z, 12, seed=6)["coords"])
    assert all(is_totally_positive(C) for C in cloud["exact_C"])
    assert all(in_interior(Y, Z, 2) for Y in cloud["exact_Y"])
    assert np.allclose(cloud["Y"], cloud["C"] @ np.array(Z, dtype=float))
    with pytest.raises(DimensionError):
        sample_images(PARAMS, moment_curve_data(range(6), 3), 2)


def test_other_sampling_methods():
    for method in ("moment", "bridge"):
        cloud = sample_images(PARAMS, Z, 3, seed=2, method=method)
        assert cloud["method"] == method and all(in_interior(Y, Z, 2) for Y in cloud["exact_Y"])


def test_boundary_samples():
    f = (2, 3, 4, 7, 6, 11)
    cloud = boundary_samples(f, Z, 5, seed=1)
    assert cloud["coords"].shape == (5, 4) and cloud["method"] == "bridge-chart"
    assert all(cell_of(C).values == f for C in cloud["exact_C"])
    assert cloud["exact_Y"] == boundary_samples(f, Z, 5, seed=1)["exact_Y"]
    assert vanishing_facets(f, Z, 2) and not any(in_interior(Y, Z, 2) for Y in cloud["exact_Y"])
    with pytest.raises(DimensionError):
        boundary_samples(f, Z[:5], 2)


def test_cloud_summary():
    cloud = sample_images(PARAMS, Z, 40, seed=3)
    summary = cloud_summary(cloud["coords"])
    assert summary["count"] == 40 and summary["dimension"] == 4 and summary["effective_dimension"] == 4
    assert np.all(np.diff(summary["spectrum"]) <= 0) and summary["mean"].shape == (4,)
    low, high = summary["bounding_box"]
    assert np.all(low <= summary["mean"]) and np.all(summary["mean"] <= high)
    line = cloud_summary([[t, 2 * t, 1.0] for t in range(5)])
    assert line["effective_dimension"] == 1 and cloud_summary([[1.0, 2.0]])["effective_dimension"] == 0
