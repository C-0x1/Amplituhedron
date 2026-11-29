"""Boundary proximity regressor: R^2 on seeded data, predictions and validation."""

from __future__ import annotations

import numpy as np
import pytest

from amplituhedron.ai.proximity import (
    ProximityDataset,
    boundary_proximity_dataset,
    fit_proximity_regressor,
    r2_score,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.boundary_detector import boundary_distance
from amplituhedron.grassmannian.sampling import sample_positive


@pytest.fixture(scope="module")
def dataset() -> ProximityDataset:
    return boundary_proximity_dataset(2, 6, 200, seed=7)


def test_the_regressor_explains_more_than_half_the_variance_on_seeded_data(dataset):
    model = fit_proximity_regressor(dataset)
    assert model.test_r2 is not None and model.test_r2 > 0.5
    assert model.train_r2 > 0.5
    assert model.status is Status.NUMERIC


def test_the_prediction_is_close_to_the_exact_boundary_distance_of_a_new_point(dataset):
    model = fit_proximity_regressor(dataset)
    C = sample_positive(2, 6, method="cauchy", seed=10_000).matrix
    exact = float(np.log10(float(boundary_distance(C))))
    assert abs(model.predict_log10(C) - exact) < 1.0


def test_the_dataset_has_one_row_per_point_and_one_column_per_minor(dataset):
    assert dataset.features.shape == (200, 15)
    assert dataset.target.shape == (200,)
    assert dataset.subsets == tuple(sorted(dataset.subsets))
    assert dataset.status is Status.NUMERIC


def test_the_dataset_is_reproducible_for_a_fixed_seed():
    first = boundary_proximity_dataset(2, 5, 12, seed=3)
    second = boundary_proximity_dataset(2, 5, 12, seed=3)
    assert np.array_equal(first.features, second.features)
    assert np.array_equal(first.target, second.target)


def test_the_target_is_the_log_of_the_smallest_scaled_minor(dataset):
    assert np.allclose(dataset.target, dataset.features.min(axis=1))


def test_r2_is_one_for_a_perfect_prediction_and_zero_for_a_constant_guess():
    assert r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert r2_score([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == 0.0


def test_r2_handles_constant_targets():
    assert r2_score([2.0, 2.0], [2.0, 2.0]) == 1.0
    assert r2_score([2.0, 2.0], [2.0, 3.0]) == 0.0


def test_r2_rejects_mismatched_or_empty_inputs():
    with pytest.raises(ValidationError, match="same shape"):
        r2_score([1.0, 2.0], [1.0])
    with pytest.raises(ValidationError, match="same shape"):
        r2_score([], [])


def test_invalid_grassmannians_and_counts_are_rejected():
    with pytest.raises(ValidationError, match="0 < k < n"):
        boundary_proximity_dataset(3, 3, 20)
    with pytest.raises(ValidationError, match="at least 10"):
        boundary_proximity_dataset(2, 5, 4)


def test_a_negative_ridge_penalty_is_rejected(dataset):
    with pytest.raises(ValidationError, match="non-negative"):
        fit_proximity_regressor(dataset, alpha=-1.0)


def test_a_dataset_too_small_to_split_is_rejected():
    tiny = boundary_proximity_dataset(2, 5, 10, seed=1)
    with pytest.raises(ValidationError, match="too small"):
        fit_proximity_regressor(tiny, train_fraction=0.95)
