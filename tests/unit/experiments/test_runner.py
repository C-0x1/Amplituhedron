"""The experiment runner: complete records, pausing, limits and failures."""

from __future__ import annotations

from datetime import datetime

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig, register_task, unregister_task
from amplituhedron.experiments.runner import STATES, ExperimentRecord, ExperimentRunner

CENSUS = ExperimentConfig("census", "cell_census", {"k": 2, "n": 4})
SAMPLING = ExperimentConfig("sampling", "sample_positivity", {"k": 2, "n": 5, "count": 6}, seed=11)


@pytest.fixture
def custom_tasks():
    def counting(config, rng, step):
        total = 0
        for index in range(config.parameters["units"]):
            total += int(rng.integers(0, 100))
            step({"done": index + 1})
            yield
        return {"total": total}

    def failing(config, rng, step):
        yield
        raise RuntimeError("deliberate failure")

    names = {
        "test_counting": counting,
        "test_failing": failing,
        "test_atomic": lambda config, rng, step: {"answer": 42, "validation": {"checked": True}},
        "test_not_a_dict": lambda config, rng, step: [1, 2, 3],
    }
    for name, fn in names.items():
        register_task(name, fn)
    yield
    for name in names:
        unregister_task(name)


def test_cell_census_run_records_f_vector_duration_and_status():
    runner = ExperimentRunner(CENSUS)
    assert runner.state == "idle" and runner.result.status == "idle"
    record = runner.run()
    assert record.status == "done" and runner.state == "done"
    assert record.outputs["f_vector"] == [6, 12, 10, 4, 1]
    assert record.duration > 0
    assert record.validation["euler_characteristic_is_one"] is True
    assert "validation" not in record.outputs
    assert len(record.id) == 32 and int(record.id, 16) >= 0
    assert datetime.fromisoformat(record.started) <= datetime.fromisoformat(record.finished)
    assert record.environment["packages"]["amplituhedron"]
    assert record.environment["python"].count(".") == 2
    assert runner.progress == {"done": 33, "total": 33}


def test_pause_and_resume_reach_the_outputs_of_an_uninterrupted_run():
    straight = ExperimentRunner(SAMPLING).run()
    runner = ExperimentRunner(SAMPLING)
    assert runner.step() == "running"
    assert runner.step() == "running"
    runner.pause()
    assert runner.state == "paused" and runner.result.status == "paused"
    assert runner.result.finished is None
    with pytest.raises(ValidationError, match="paused"):
        runner.step()
    with pytest.raises(ValidationError, match="paused"):
        runner.run()
    record = runner.resume()
    assert record.status == "done"
    assert record.outputs == straight.outputs
    assert record.id != straight.id


def test_stepping_alone_finishes_the_run_and_then_does_nothing():
    runner = ExperimentRunner(SAMPLING)
    states = []
    while runner.state not in ("done", "failed"):
        states.append(runner.step())
    assert states == ["running"] * 6 + ["done"] and runner.steps == 7
    assert runner.step() == "done" and runner.steps == 7
    assert runner.result.outputs == ExperimentRunner(SAMPLING).run().outputs


def test_resume_without_finishing_and_state_errors():
    runner = ExperimentRunner(SAMPLING)
    with pytest.raises(ValidationError, match="only a running"):
        runner.pause()
    with pytest.raises(ValidationError, match="only a paused"):
        runner.resume()
    runner.step()
    runner.pause()
    assert runner.resume(finish=False).status == "running"
    assert runner.run().status == "done"
    assert set(STATES) == {"idle", "running", "paused", "done", "failed"}


def test_a_listener_can_pause_a_run_from_inside(custom_tasks):
    runner = ExperimentRunner(ExperimentConfig("c", "test_counting", {"units": 5}))
    runner.add_listener(lambda r: r.pause() if r.steps == 2 and r.state == "running" else None)
    assert runner.run().status == "paused"
    assert runner.progress == {"done": 2}
    finished = runner.resume()
    assert finished.status == "done"
    assert (
        finished.outputs
        == ExperimentRunner(ExperimentConfig("c", "test_counting", {"units": 5})).run().outputs
    )


def test_atomic_task_runs_in_one_step_and_separates_validation(custom_tasks):
    record = ExperimentRunner(ExperimentConfig("a", "test_atomic")).run()
    assert record.status == "done"
    assert record.outputs == {"answer": 42} and record.validation == {"checked": True}


def test_failures_are_recorded_not_raised(custom_tasks):
    record = ExperimentRunner(ExperimentConfig("f", "test_failing")).run()
    assert record.status == "failed" and record.finished is not None
    assert record.outputs == {"error": "RuntimeError: deliberate failure"}
    wrong = ExperimentRunner(ExperimentConfig("w", "test_not_a_dict")).run()
    assert wrong.status == "failed" and "not a dictionary" in wrong.outputs["error"]
    bad = ExperimentRunner(ExperimentConfig("b", "cell_census", {"k": 5, "n": 4})).run()
    assert bad.status == "failed" and "0 < k < n" in bad.outputs["error"]


def test_limits_stop_a_run(custom_tasks):
    limited = ExperimentConfig("l", "test_counting", {"units": 50}, limits={"max_steps": 3})
    runner = ExperimentRunner(limited)
    record = runner.run()
    assert record.status == "failed" and runner.steps == 3
    assert "step limit" in record.outputs["error"]
    timed = ExperimentConfig("t", "test_counting", {"units": 50}, limits={"max_seconds": 1e-12})
    assert "time limit" in ExperimentRunner(timed).run().outputs["error"]
    roomy = ExperimentConfig("r", "test_counting", {"units": 3}, limits={"max_steps": 100})
    assert ExperimentRunner(roomy).run().status == "done"


def test_unknown_task_is_refused_at_construction():
    with pytest.raises(ValidationError, match="unknown task"):
        ExperimentRunner(ExperimentConfig("x", "no_such_task"))


def test_finished_record_goes_to_the_registry_once(custom_tasks):
    class Store:
        def __init__(self):
            self.records = []

        def add(self, record):
            self.records.append(record)

    store = Store()
    runner = ExperimentRunner(CENSUS, registry=store)
    runner.add_artifact("figures/census.png")
    runner.run()
    runner.step()
    assert [r.status for r in store.records] == ["done"]
    assert store.records[0].artifacts == ["figures/census.png"]
    ExperimentRunner(ExperimentConfig("f", "test_failing"), registry=store).run()
    assert [r.status for r in store.records] == ["done", "failed"]


def test_record_round_trip():
    record = ExperimentRunner(SAMPLING).run()
    assert ExperimentRecord.from_dict(record.to_dict()) == record
    with pytest.raises(ValidationError, match="missing record keys"):
        ExperimentRecord.from_dict({"id": "abc"})
