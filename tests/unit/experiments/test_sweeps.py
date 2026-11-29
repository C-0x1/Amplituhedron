"""Grids, random search, limited sweeps and tables of sweep results."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.sweeps import Sweep, grid, random_search, run_sweep, sweep_table

BASE = ExperimentConfig("census", "cell_census", {"k": 1})


def test_grid_is_the_cartesian_product_in_order():
    assert grid(k=[1, 2], n=[4, 5]) == [
        {"k": 1, "n": 4},
        {"k": 1, "n": 5},
        {"k": 2, "n": 4},
        {"k": 2, "n": 5},
    ]
    assert grid() == [{}]
    with pytest.raises(ValidationError, match="no values"):
        grid(k=[])


def test_random_search_is_reproducible_and_stays_in_the_space():
    space = {"k": [1, 2, 3], "n": [6, 7]}
    first = random_search(space, 10, seed=5)
    assert first == random_search(space, 10, seed=5)
    assert first != random_search(space, 10, seed=6)
    assert len(first) == 10
    assert all(p["k"] in (1, 2, 3) and p["n"] in (6, 7) for p in first)
    with pytest.raises(ValidationError, match="count >= 1"):
        random_search(space, 0)
    with pytest.raises(ValidationError, match="no values"):
        random_search({"k": []}, 1)


def test_sweep_over_n_returns_one_record_per_point():
    sweep = run_sweep(BASE, grid(n=[3, 4, 5]))
    assert isinstance(sweep, Sweep) and isinstance(sweep, list)
    assert len(sweep) == 3 and not sweep.truncated and sweep.reason is None
    assert [r.outputs["n"] for r in sweep] == [3, 4, 5]
    assert [r.config.name for r in sweep] == ["census[0]", "census[1]", "census[2]"]
    assert [r.outputs["total"] for r in sweep] == [7, 15, 31]
    assert all(r.status == "done" for r in sweep)


def test_max_runs_truncates_the_sweep():
    sweep = run_sweep(BASE, grid(n=[3, 4, 5]), limits={"max_runs": 2})
    assert len(sweep) == 2 and sweep.truncated is True
    assert "max_runs = 2" in sweep.reason
    assert [r.outputs["n"] for r in sweep] == [3, 4]


def test_max_seconds_truncates_the_sweep(monkeypatch):
    from amplituhedron.experiments import sweeps

    # start at 0 s; the first check finds 0 s (run one batch); the second finds 1 s (stop)
    readings = iter([0.0, 0.0, 1.0])
    monkeypatch.setattr(sweeps, "_now", lambda: next(readings, 1.0))
    sweep = run_sweep(BASE, grid(n=[3, 4, 5]), limits={"max_seconds": 0.5})
    assert len(sweep) == 1 and sweep.truncated and "max_seconds" in sweep.reason


def test_points_can_override_configuration_fields():
    points = [{"seed": 1, "n": 3}, {"seed": 2, "n": 3}]
    sweep = run_sweep(BASE, points)
    assert [r.config.seed for r in sweep] == [1, 2]
    assert sweep[0].config.parameters == {"k": 1, "n": 3}


def test_threads_give_the_same_records_in_the_same_order():
    serial = run_sweep(BASE, grid(n=[3, 4, 5]))
    threaded = run_sweep(BASE, grid(n=[3, 4, 5]), workers=2)
    assert [r.outputs for r in threaded] == [r.outputs for r in serial]
    assert [r.config.name for r in threaded] == [r.config.name for r in serial]


def test_sweep_records_go_to_the_registry():
    with ExperimentRegistry(":memory:") as registry:
        run_sweep(BASE, grid(n=[3, 4]), registry=registry)
        assert len(registry) == 2


def test_sweep_refuses_bad_limits_and_workers():
    with pytest.raises(ValidationError, match="unknown sweep limits"):
        run_sweep(BASE, grid(n=[3]), limits={"max_memory": 1})
    with pytest.raises(ValidationError, match="positive number"):
        run_sweep(BASE, grid(n=[3]), limits={"max_runs": 0})
    with pytest.raises(ValidationError, match="workers must be a positive integer"):
        run_sweep(BASE, grid(n=[3]), workers=0)


def test_sweep_table_selects_columns_by_name_path_or_field():
    sweep = run_sweep(BASE, grid(n=[3, 4]))
    rows = sweep_table(
        sweep, ["n", "outputs.total", "status", "config.seed", "validation.euler_characteristic_is_one"]
    )
    assert rows == [
        {
            "n": 3,
            "outputs.total": 7,
            "status": "done",
            "config.seed": 12345,
            "validation.euler_characteristic_is_one": True,
        },
        {
            "n": 4,
            "outputs.total": 15,
            "status": "done",
            "config.seed": 12345,
            "validation.euler_characteristic_is_one": True,
        },
    ]
    assert sweep_table(sweep, ["no_such_column", "outputs.missing.deeper"])[0] == {
        "no_such_column": None,
        "outputs.missing.deeper": None,
    }
