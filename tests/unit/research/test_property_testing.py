"""Property testing: registry, seeded runs, counterexample replay and Hypothesis strategies."""

from __future__ import annotations

import pytest
from hypothesis import given, settings

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng, spawn_seeds
from amplituhedron.core.status import Status
from amplituhedron.physics.kinematics import validate_kinematics
from amplituhedron.research.property_testing import (
    cells,
    get_property,
    kinematics,
    positive_matrices,
    properties,
    property_test,
    run_property,
    unregister_property,
)

PRE_REGISTERED = {
    "plucker_relations",
    "necklace_roundtrip",
    "bridge_positivity",
    "shift_preserves_positivity",
    "momentum_conservation",
    "form_independence",
}


@pytest.fixture
def scratch_property():
    names: list[str] = []

    def register(name, strategy, predicate):
        property_test(name, strategy)(predicate)
        names.append(name)
        return name

    yield register
    for name in names:
        unregister_property(name)


def test_plucker_relations_pass_on_twenty_seeded_cases():
    result = run_property("plucker_relations", 20, 0)
    assert result.value["passed"] is True
    assert result.value["checked"] == 20
    assert result.value["counterexample"] is None
    assert result.status is Status.EXPERIMENTAL


def test_all_pre_registered_properties_pass_a_small_run():
    assert set(properties()) >= PRE_REGISTERED
    for name in sorted(PRE_REGISTERED):
        result = run_property(name, trials=6, seed=3)
        assert result.value["passed"] is True, name


def test_runs_are_reproducible_from_the_seed():
    first = run_property("necklace_roundtrip", trials=8, seed=11)
    second = run_property("necklace_roundtrip", trials=8, seed=11)
    assert first.value == second.value


def test_failing_property_reports_a_replayable_counterexample(scratch_property):
    name = scratch_property(
        "test_small_integers",
        lambda rng: int(rng.integers(0, 100)),
        lambda case: case < 90,
    )
    result = run_property(name, trials=200, seed=5)
    assert result.value["passed"] is False
    counterexample = result.value["counterexample"]
    assert counterexample >= 90
    # the failing case can be regenerated from its recorded seed
    assert get_property(name).strategy(make_rng(result.value["case_seed"])) == counterexample
    assert result.value["checked"] <= 200


def test_predicate_exception_is_recorded_as_an_error(scratch_property):
    name = scratch_property(
        "test_raises",
        lambda rng: int(rng.integers(0, 3)),
        lambda case: 1 // (case - case),
    )
    result = run_property(name, trials=3, seed=0)
    assert result.value["passed"] is False
    assert "ZeroDivisionError" in result.value["error"]


def test_unknown_property_and_bad_trials_raise():
    with pytest.raises(ValidationError):
        run_property("no_such_property")
    with pytest.raises(ValidationError):
        run_property("plucker_relations", trials=0)


def test_duplicate_registration_needs_replace(scratch_property):
    name = scratch_property("test_dup", lambda rng: 0, lambda case: True)
    with pytest.raises(ValidationError):
        property_test(name, lambda rng: 0)(lambda case: True)
    property_test(name, lambda rng: 0, replace=True)(lambda case: True)
    assert run_property(name, trials=2).value["passed"] is True


def test_unregister_unknown_raises():
    with pytest.raises(ValidationError):
        unregister_property("never_registered")


def test_spawned_seeds_are_distinct_and_stable():
    seeds = spawn_seeds(7, 5)
    assert len(set(seeds)) == 5
    assert spawn_seeds(7, 5) == seeds


@settings(max_examples=15, deadline=None)
@given(positive_matrices(2, 4))
def test_hypothesis_positive_matrices_have_positive_maximal_minors(matrix):
    from amplituhedron.grassmannian.plucker import plucker_coordinates

    assert all(value > 0 for value in plucker_coordinates(matrix).values())


@settings(max_examples=10, deadline=None)
@given(cells(2, 4))
def test_hypothesis_cells_have_a_necklace_roundtrip(cell):
    from amplituhedron.positroids.necklace import affine_from_necklace, is_necklace, necklace_from_affine

    neck = necklace_from_affine(cell)
    assert is_necklace(neck)
    assert affine_from_necklace(neck).values == cell.values


@settings(max_examples=10, deadline=None)
@given(kinematics(5))
def test_hypothesis_kinematics_conserve_momentum(kin):
    assert validate_kinematics(kin).value["valid"] is True
