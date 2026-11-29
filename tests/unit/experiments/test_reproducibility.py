"""Environment capture, reruns from stored records, record comparison and reproducibility checks."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.reproducibility import (
    capture_environment,
    compare_records,
    reproduce,
    verify_reproducible,
)
from amplituhedron.experiments.runner import ExperimentRunner

CENSUS = ExperimentConfig("census", "cell_census", {"k": 2, "n": 4})


def test_capture_environment_has_the_listed_keys():
    env = capture_environment(precision_digits=40, seed=7)
    assert set(env) == {
        "python",
        "platform",
        "amplituhedron",
        "packages",
        "git_revision",
        "precision_digits",
        "seed",
    }
    assert set(env["packages"]) == {"numpy", "scipy", "sympy", "mpmath", "networkx", "matplotlib", "plotly"}
    assert env["precision_digits"] == 40 and env["seed"] == 7
    assert env["packages"]["numpy"] is not None
    assert env["git_revision"] is None or len(env["git_revision"]) == 40


def test_capture_environment_defaults_to_the_configuration():
    from amplituhedron.core.configuration import get_config

    env = capture_environment()
    assert env["precision_digits"] == get_config().precision_digits
    assert env["seed"] == get_config().seed


def test_verify_reproducible_cell_census_is_true():
    assert verify_reproducible(CENSUS) is True


def test_verify_reproducible_detects_a_difference(monkeypatch):
    from amplituhedron.experiments import reproducibility

    calls = iter([{"x": 1}, {"x": 2}])
    monkeypatch.setattr(reproducibility.ExperimentRunner, "run", lambda self: _fake(next(calls)))
    assert verify_reproducible(CENSUS) is False


def _fake(outputs):
    from amplituhedron.experiments.runner import ExperimentRecord

    return ExperimentRecord("0" * 32, CENSUS, None, None, 0.0, outputs, {}, {}, "done", [])


def test_verify_reproducible_needs_two_finished_runs():
    with pytest.raises(ValidationError, match="at least two runs"):
        verify_reproducible(CENSUS, times=1)
    failing = ExperimentConfig("bad", "cell_census", {"k": 9, "n": 4})
    with pytest.raises(ValidationError, match="did not finish"):
        verify_reproducible(failing)


def test_reproduce_gives_equal_outputs_and_a_new_id():
    original = ExperimentRunner(CENSUS).run()
    again = reproduce(original)
    assert again.outputs == original.outputs
    assert again.id != original.id and again.status == "done"
    assert again.config == original.config


def test_compare_records_reports_equal_runs():
    original = ExperimentRunner(CENSUS).run()
    verdict = compare_records(original, reproduce(original))
    assert verdict == {
        "same_configuration": True,
        "outputs_equal": True,
        "differing_outputs": [],
        "validation_equal": True,
        "environment_differences": [],
        "status": ("done", "done"),
    }


def test_compare_records_lists_differing_outputs_and_configurations():
    first = ExperimentRunner(CENSUS).run()
    second = ExperimentRunner(ExperimentConfig("census", "cell_census", {"k": 2, "n": 5})).run()
    verdict = compare_records(first, second)
    assert verdict["same_configuration"] is False
    assert verdict["outputs_equal"] is False
    assert set(verdict["differing_outputs"]) >= {"n", "f_vector", "total"}


def test_compare_records_reports_environment_differences():
    first = ExperimentRunner(CENSUS).run()
    second = ExperimentRunner(CENSUS).run()
    second.environment["packages"] = {**second.environment["packages"], "numpy": "0.0.0"}
    second.environment["python"] = "0.0"
    verdict = compare_records(first, second)
    assert verdict["outputs_equal"] is True
    assert verdict["environment_differences"] == ["packages", "python"]
