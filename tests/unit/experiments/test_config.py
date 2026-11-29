"""Experiment configurations, the task registry and the built-in tasks."""

from __future__ import annotations

from fractions import Fraction

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.experiments.config import (
    ExperimentConfig,
    available_tasks,
    get_task,
    register_task,
    unregister_task,
)


def _exhaust(config):
    """Run a task to its end without the runner and return (outputs, number of progress calls)."""
    calls = []
    work = get_task(config.task)(config, make_rng(config.seed), calls.append)
    try:
        while True:
            next(work)
    except StopIteration as stop:
        return stop.value, calls


def test_builtin_tasks_are_registered():
    assert {"cell_census", "form_independence", "sample_positivity"} <= set(available_tasks())


def test_unknown_task_raises_validation_error():
    with pytest.raises(ValidationError, match="unknown task"):
        ExperimentConfig("x", "no_such_task").validate()
    with pytest.raises(ValidationError, match="unknown task"):
        get_task("no_such_task")


def test_round_trip_and_unknown_keys():
    config = ExperimentConfig("c", "cell_census", {"k": 2, "n": 5}, seed=7, limits={"max_steps": 50})
    data = config.to_dict()
    assert ExperimentConfig.from_dict(data) == config
    data["parameters"]["k"] = 99
    assert config.parameters["k"] == 2  # to_dict returned a deep copy
    with pytest.raises(ValidationError, match="unknown configuration keys"):
        ExperimentConfig.from_dict({"name": "c", "task": "cell_census", "colour": "blue"})
    with pytest.raises(ValidationError, match="missing configuration keys"):
        ExperimentConfig.from_dict({"name": "c"})


def test_hash_depends_on_what_determines_the_outputs_only():
    base = ExperimentConfig("a", "cell_census", {"k": 2, "n": 4})
    relabelled = ExperimentConfig("b", "cell_census", {"n": 4, "k": 2}, notes="same computation")
    assert base.config_hash() == relabelled.config_hash()
    for changed in (
        ExperimentConfig("a", "cell_census", {"k": 2, "n": 5}),
        ExperimentConfig("a", "cell_census", {"k": 2, "n": 4}, seed=1),
        ExperimentConfig("a", "cell_census", {"k": 2, "n": 4}, precision_digits=30),
        ExperimentConfig("a", "cell_census", {"k": 2, "n": 4}, algorithm="other"),
        ExperimentConfig("a", "cell_census", {"k": 2, "n": 4}, limits={"max_steps": 9}),
        ExperimentConfig("a", "sample_positivity", {"k": 2, "n": 4}),
    ):
        assert changed.config_hash() != base.config_hash()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": " "}, "name must be"),
        ({"seed": -1}, "seed must be"),
        ({"seed": True}, "seed must be"),
        ({"precision_digits": 0}, "precision_digits must be"),
        ({"algorithm": ""}, "algorithm must be"),
        ({"notes": 3}, "notes must be"),
        ({"parameters": {1: 2}}, "string keys"),
        ({"parameters": {"f": object()}}, "cannot serialise"),
        ({"limits": {"max_runs": 3}}, "unknown limit"),
        ({"limits": {"max_steps": 0}}, "positive number"),
        ({"limits": {"max_seconds": True}}, "positive number"),
        ({"limits": [1]}, "limits must be"),
    ],
)
def test_validate_refuses_malformed_fields(changes, message):
    fields = {"name": "ok", "task": "cell_census", **changes}
    with pytest.raises(ValidationError, match=message):
        ExperimentConfig(**fields).validate()


def test_register_and_unregister_custom_task():
    register_task("test_constant", lambda config, rng, step: {"value": 42})
    try:
        assert "test_constant" in available_tasks()
        with pytest.raises(ValidationError, match="already registered"):
            register_task("test_constant", lambda config, rng, step: {})
        register_task("test_constant", lambda config, rng, step: {"value": 43}, replace=True)
        assert get_task("test_constant")(None, None, None) == {"value": 43}
    finally:
        unregister_task("test_constant")
    assert "test_constant" not in available_tasks()
    with pytest.raises(ValidationError, match="callable"):
        register_task("bad", 3)
    with pytest.raises(ValidationError, match="non-empty"):
        register_task("", lambda config, rng, step: {})


def test_cell_census_counts_cells_by_dimension():
    outputs, calls = _exhaust(ExperimentConfig("c", "cell_census", {"k": 2, "n": 4}))
    assert outputs["f_vector"] == [6, 12, 10, 4, 1]
    assert outputs["total"] == 33 and outputs["euler_characteristic"] == 1
    assert outputs["status"] == "exact"
    assert all(outputs["validation"].values())
    assert calls[-1] == {"done": 33, "total": 33} and len(calls) == 5  # chunks of eight cells


def test_cell_census_refuses_bad_parameters():
    with pytest.raises(ValidationError, match="0 < k < n"):
        _exhaust(ExperimentConfig("c", "cell_census", {"k": 4, "n": 4}))
    with pytest.raises(ValidationError, match="integer parameter k"):
        _exhaust(ExperimentConfig("c", "cell_census", {"n": 4}))


def test_sample_positivity_finds_only_totally_positive_points():
    config = ExperimentConfig("s", "sample_positivity", {"k": 2, "n": 5, "count": 6}, seed=3)
    outputs, calls = _exhaust(config)
    assert outputs["counts"] == {"totally-positive": 6, "totally-nonnegative": 0, "not-positive": 0}
    assert outputs["validation"] == {"all_totally_positive": True}
    assert isinstance(outputs["smallest_minor"], Fraction) and outputs["smallest_minor"] > 0
    assert len(outputs["sample_seeds"]) == 6 and len(calls) == 6
    again, _ = _exhaust(config)
    assert again == outputs  # the seed fixes every sample
    other, _ = _exhaust(ExperimentConfig("s", "sample_positivity", {"k": 2, "n": 5, "count": 6}, seed=4))
    assert other["sample_seeds"] != outputs["sample_seeds"]


def test_sample_positivity_algorithm_selects_the_sampler():
    config = ExperimentConfig("s", "sample_positivity", {"k": 2, "n": 4, "count": 2}, algorithm="moment")
    outputs, _ = _exhaust(config)
    assert outputs["method"] == "moment" and outputs["validation"]["all_totally_positive"]
    with pytest.raises(ValidationError, match="unknown sampling method"):
        _exhaust(ExperimentConfig("s", "sample_positivity", {"k": 2, "n": 4}, algorithm="nonsense"))


@pytest.mark.parametrize("data", ["default", "cauchy"])
def test_form_independence_is_exact_zero_discrepancy(data):
    config = ExperimentConfig("f", "form_independence", {"n": 6, "m": 2, "points": 3}, algorithm=data)
    outputs, calls = _exhaust(config)
    assert outputs["max_discrepancy"] == 0
    assert outputs["validation"] == {"independent_of_triangulation": True}
    assert outputs["values_compared"] + outputs["spurious_pole_skips"] == 3 * 6
    assert outputs["values_compared"] >= 3 * 2 and len(calls) == 3


def test_form_independence_in_three_dimensions_and_bad_input():
    outputs, _ = _exhaust(ExperimentConfig("f", "form_independence", {"n": 6, "m": 3, "points": 2}))
    assert outputs["max_discrepancy"] == 0 and outputs["values_compared"] > 2
    with pytest.raises(ValidationError, match="n >= m \\+ 2"):
        _exhaust(ExperimentConfig("f", "form_independence", {"n": 3, "m": 2}))
    with pytest.raises(ValidationError, match="knows the data"):
        _exhaust(ExperimentConfig("f", "form_independence", {"n": 5}, algorithm="nonsense"))


def test_form_independence_skips_fans_with_a_spurious_pole(monkeypatch):
    # weights (1, 0, 1, 0, 0, 0) put Y on the chord from vertex 1 to vertex 3, which is an
    # internal edge of the fans from 1 and from 3 only
    weights = iter([Fraction(1), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)])
    monkeypatch.setattr(
        "amplituhedron.experiments.config.random_positive_fraction", lambda rng: next(weights)
    )
    outputs, _ = _exhaust(ExperimentConfig("f", "form_independence", {"n": 6, "m": 2, "points": 1}))
    assert outputs["spurious_pole_skips"] == 2 and outputs["values_compared"] == 4
    assert outputs["max_discrepancy"] == 0
