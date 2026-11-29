"""Projections: explained variance sums to one, and every picture carries its disclaimer."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from amplituhedron.ai.reduce import DISCLAIMER, Projection, embed_2d, explained_variance, pca
from amplituhedron.core.errors import OptionalDependencyError, ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_positive


def _positive_points(count: int = 30) -> np.ndarray:
    rows = []
    for seed in range(count):
        C = sample_positive(2, 5, method="cauchy", seed=seed).matrix
        rows.append([float(x) for row in C for x in row])
    return np.asarray(rows)


def test_the_explained_variance_of_the_full_spectrum_sums_to_one():
    result = explained_variance(_positive_points())
    assert pytest.approx(sum(result.value), abs=1e-12) == 1.0
    assert result.value == sorted(result.value, reverse=True)
    assert result.status is Status.NUMERIC


def test_pca_at_full_dimension_keeps_all_the_variance():
    points = _positive_points()
    projection = pca(points, dim=points.shape[1])
    assert pytest.approx(sum(projection.explained_variance_ratio), abs=1e-12) == 1.0
    assert projection.retained_variance == pytest.approx(1.0)


def test_pca_coordinates_have_the_stated_variances():
    points = _positive_points()
    projection = pca(points, dim=3)
    variances = projection.coordinates.var(axis=0)
    total = explained_variance(points).value
    expected = projection.explained_variance_ratio[0] / sum(total[:3])
    assert np.allclose(variances[0] / variances.sum(), expected)


def test_rank_one_data_has_a_single_informative_component():
    line = np.column_stack([np.arange(6.0), 2 * np.arange(6.0), -np.arange(6.0)])
    ratios = explained_variance(line).value
    assert ratios[0] == pytest.approx(1.0)
    assert all(r < 1e-12 for r in ratios[1:])


def test_every_projection_carries_the_disclaimer():
    projection = embed_2d(_positive_points())
    assert isinstance(projection, Projection)
    assert projection.disclaimer == DISCLAIMER
    assert "do not certify" in projection.disclaimer
    assert projection.status is Status.NUMERIC


def test_embed_2d_with_pca_has_two_columns_and_a_pca_label():
    projection = embed_2d(_positive_points())
    assert projection.coordinates.shape == (30, 2)
    assert projection.method == "pca"
    assert projection.retained_variance is not None


def test_embed_2d_with_tsne_uses_scikit_learn_when_it_is_installed():
    pytest.importorskip("sklearn")
    projection = embed_2d(_positive_points(), method="tsne", seed=0)
    assert projection.coordinates.shape == (30, 2)
    assert projection.method == "tsne"
    assert projection.retained_variance is None


def test_tsne_without_scikit_learn_explains_the_optional_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    with pytest.raises(OptionalDependencyError, match="ml"):
        embed_2d(_positive_points(), method="tsne")


def test_pca_rejects_dimensions_outside_the_available_range():
    with pytest.raises(ValidationError, match="dim must be between"):
        pca(_positive_points(), dim=0)
    with pytest.raises(ValidationError, match="dim must be between"):
        pca(_positive_points(), dim=99)


def test_one_dimensional_or_too_short_input_is_rejected():
    with pytest.raises(ValidationError, match="two-dimensional"):
        explained_variance([1.0, 2.0, 3.0])
    with pytest.raises(ValidationError, match="two-dimensional"):
        pca([[1.0, 2.0]], dim=1)


def test_non_finite_input_is_rejected():
    with pytest.raises(ValidationError, match="finite"):
        explained_variance([[0.0, 1.0], [float("inf"), 2.0]])


def test_points_without_variance_are_rejected():
    with pytest.raises(ValidationError, match="no variance"):
        explained_variance([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])


def test_an_unknown_embedding_method_is_rejected():
    with pytest.raises(ValidationError, match="'pca' or 'tsne'"):
        embed_2d(_positive_points(), method="umap")


def test_tsne_needs_enough_points():
    with pytest.raises(ValidationError, match="at least 5"):
        embed_2d([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 7.0]], method="tsne")
