"""Active boundary seeker: the target minor drops by at least a factor 100 within the positive cell."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from amplituhedron.ai.boundary_seeker import seek_boundary
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status


@pytest.fixture(scope="module")
def run():
    return seek_boundary(2, 5, (1, 3), seed=0, steps=200)


def test_the_target_scaled_minor_falls_by_a_factor_of_at_least_one_hundred(run):
    assert run.value["reduction"] >= 100
    assert run.value["end_value"] < run.value["start_value"]
    assert run.status is Status.NUMERIC


def test_the_recorded_path_starts_at_the_start_and_ends_below_it(run):
    path = run.value["path"]
    assert path[0]["step"] == 0
    assert path[-1]["target_value"] < path[0]["target_value"]
    assert len(path) == run.value["iterations"] + 1


def test_the_reached_boundary_distance_is_the_smallest_non_zero_scaled_minor(run):
    matrix = np.asarray(run.value["matrix"], dtype=float)
    minors = {
        I: abs(np.linalg.det(matrix[:, [i - 1 for i in I]])) for I in itertools.combinations(range(1, 6), 2)
    }
    top = max(minors.values())
    scaled = [v / top for v in minors.values() if v > 0]
    assert run.value["boundary_distance"] == pytest.approx(min(scaled))
    assert run.value["boundary_distance"] <= run.value["end_value"] + 1e-15


def test_the_point_reached_stays_totally_positive(run):
    matrix = np.asarray(run.value["matrix"], dtype=float)
    dets = [np.linalg.det(matrix[:, [i - 1 for i in I]]) for I in itertools.combinations(range(1, 6), 2)]
    assert all(d > 0 for d in dets)


def test_the_point_has_one_bridge_parameter_per_dimension(run):
    assert run.value["dimension"] == 2 * (5 - 2)
    assert len(run.value["alphas"]) == run.value["dimension"]
    assert all(a > 0 for a in run.value["alphas"])


def test_the_search_is_reproducible_for_a_fixed_seed():
    first = seek_boundary(2, 4, (1, 3), seed=5, steps=60)
    second = seek_boundary(2, 4, (1, 3), seed=5, steps=60)
    assert first.value["end_value"] == second.value["end_value"]


def test_floor_violations_are_reported_as_a_list(run):
    assert isinstance(run.value["floor_violations"], list)
    assert run.value["message"]


def test_an_invalid_grassmannian_is_rejected():
    with pytest.raises(ValidationError, match="0 < k < n"):
        seek_boundary(4, 4, (1, 2, 3, 4))


def test_a_target_with_the_wrong_size_is_rejected():
    with pytest.raises(ValidationError, match="distinct increasing"):
        seek_boundary(2, 5, (1, 2, 3))


def test_a_repeated_or_unsorted_target_is_rejected():
    with pytest.raises(ValidationError, match="distinct increasing"):
        seek_boundary(2, 5, (3, 1))
    with pytest.raises(ValidationError, match="distinct increasing"):
        seek_boundary(2, 5, (2, 2))


def test_target_columns_out_of_range_are_rejected():
    with pytest.raises(ValidationError, match="lie in 1"):
        seek_boundary(2, 5, (1, 6))


def test_invalid_search_settings_are_rejected():
    with pytest.raises(ValidationError, match="must be positive"):
        seek_boundary(2, 5, (1, 3), steps=0)
    with pytest.raises(ValidationError, match="must be positive"):
        seek_boundary(2, 5, (1, 3), floor=1.5)
