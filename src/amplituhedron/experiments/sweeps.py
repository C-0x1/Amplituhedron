"""Parameter sweeps: grids, random search, limited batch runs and tables of the results."""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Mapping, Sequence
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.runner import ExperimentRecord, ExperimentRunner
from amplituhedron.hpc.parallel import parallel_map

__all__ = ["Sweep", "grid", "random_search", "run_sweep", "sweep_table"]
__features__ = ("R39",)

DEFAULT_LIMITS: dict[str, float] = {"max_runs": 200, "max_seconds": 300}
_FIELDS = {field.name for field in dataclasses.fields(ExperimentConfig)} - {"parameters"}


class Sweep(list[ExperimentRecord]):
    """The records of a sweep, with the flag that says whether a limit stopped it early.

    Attributes
    ----------
    truncated
        ``True`` when a limit stopped the sweep before every point ran.
    reason
        The limit that stopped the sweep, or ``None``.
    """

    truncated: bool = False
    reason: str | None = None


def grid(**axes: Sequence[Any]) -> list[dict[str, Any]]:
    """Every combination of the given values, the last axis varying fastest.

    Examples
    --------
    >>> grid(k=[1, 2], n=[4])
    [{'k': 1, 'n': 4}, {'k': 2, 'n': 4}]
    >>> grid()
    [{}]
    """
    for name, values in axes.items():
        if not len(values):
            raise ValidationError(f"the axis {name!r} has no values")
    names = list(axes)
    return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*axes.values())]


def random_search(
    space: Mapping[str, Sequence[Any]], count: int, seed: int | None = None
) -> list[dict[str, Any]]:
    """``count`` points, each choosing one value of every axis uniformly at random.

    The same seed always gives the same points.

    Examples
    --------
    >>> points = random_search({"k": [1, 2, 3], "n": [6]}, 4, seed=5)
    >>> points == random_search({"k": [1, 2, 3], "n": [6]}, 4, seed=5)
    True
    >>> all(p["n"] == 6 and p["k"] in (1, 2, 3) for p in points)
    True
    """
    if count < 1:
        raise ValidationError(f"need count >= 1, got {count}")
    for name, values in space.items():
        if not len(values):
            raise ValidationError(f"the axis {name!r} has no values")
    rng = make_rng(seed)
    names = list(space)
    points = []
    for _ in range(count):
        point = {name: space[name][int(rng.integers(0, len(space[name])))] for name in names}
        points.append(point)
    return points


def _limits(limits: Mapping[str, float] | None) -> dict[str, float]:
    merged = {**DEFAULT_LIMITS, **(limits or {})}
    unknown = sorted(set(merged) - set(DEFAULT_LIMITS))
    if unknown:
        raise ValidationError(f"unknown sweep limits {unknown}; choose from {sorted(DEFAULT_LIMITS)}")
    for key, value in merged.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
            raise ValidationError(f"the sweep limit {key} must be a positive number, got {value!r}")
    return merged


def _configs(base: ExperimentConfig, points: Sequence[Mapping[str, Any]]) -> list[ExperimentConfig]:
    configs = []
    for index, point in enumerate(points):
        fields = {key: value for key, value in point.items() if key in _FIELDS}
        parameters = {**base.parameters, **{k: v for k, v in point.items() if k not in _FIELDS}}
        configs.append(
            dataclasses.replace(
                base, name=f"{base.name}[{index}]", parameters=parameters, **fields
            ).validate()
        )
    return configs


def _now() -> float:
    return time.perf_counter()


def _run_one(config: ExperimentConfig) -> ExperimentRecord:
    return ExperimentRunner(config).run()


def run_sweep(
    base_config: ExperimentConfig,
    points: Sequence[Mapping[str, Any]],
    limits: Mapping[str, float] | None = None,
    workers: int = 1,
    registry: ExperimentRegistry | None = None,
) -> Sweep:
    """Run ``base_config`` once for each point, in order, stopping early when a limit is reached.

    Each point overrides configuration fields (``seed``, ``precision_digits``, ``algorithm``, ...) or,
    for any other key, the task parameters.  Limits are ``max_runs`` (default 200) and ``max_seconds``
    (wall time, default 300); when one is reached the returned sweep is marked ``truncated``.
    With ``workers > 1`` the points run in threads, in batches of ``workers``; the records are still
    returned in the order of ``points``.

    Examples
    --------
    >>> base = ExperimentConfig("census", "cell_census", {"k": 1, "n": 3})
    >>> sweep = run_sweep(base, grid(n=[3, 4]))
    >>> [r.outputs["f_vector"] for r in sweep], sweep.truncated
    ([[3, 3, 1], [4, 6, 4, 1]], False)
    """
    settings = _limits(limits)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValidationError(f"workers must be a positive integer, got {workers!r}")
    pending = _configs(base_config.validate(), points)
    sweep = Sweep()
    started = _now()
    max_runs = int(settings["max_runs"])
    while pending:
        if len(sweep) >= max_runs:
            sweep.truncated, sweep.reason = True, f"max_runs = {max_runs} reached"
            break
        if _now() - started >= settings["max_seconds"]:
            sweep.truncated, sweep.reason = True, f"max_seconds = {settings['max_seconds']} reached"
            break
        size = min(workers, max_runs - len(sweep))
        batch, pending = pending[:size], pending[size:]
        records = parallel_map(_run_one, batch, workers=workers, backend="thread")
        for record in records:
            sweep.append(record)
            if registry is not None:
                registry.add(record)
    return sweep


def _lookup(record: ExperimentRecord, column: str) -> Any:
    data = record.to_dict()
    if column in data:
        return data[column]
    if "." in column:
        value: Any = data
        for part in column.split("."):
            if not isinstance(value, dict) or part not in value:
                return None
            value = value[part]
        return value
    for section in ("parameters", "outputs", "validation"):
        source = data["config"][section] if section == "parameters" else data[section]
        if column in source:
            return source[column]
    return None


def sweep_table(records: Sequence[ExperimentRecord], columns: Sequence[str]) -> list[dict[str, Any]]:
    """One row per record with the requested columns.

    A column is a top-level field (``status``, ``duration``), a dotted path (``outputs.f_vector``), or
    a bare name looked up among the task parameters, then the outputs, then the validation.

    Examples
    --------
    >>> base = ExperimentConfig("census", "cell_census", {"k": 1})
    >>> rows = sweep_table(run_sweep(base, grid(n=[3, 4])), ["n", "outputs.total", "status"])
    >>> [(row["n"], row["outputs.total"], row["status"]) for row in rows]
    [(3, 7, 'done'), (4, 15, 'done')]
    """
    return [{column: _lookup(record, column) for column in columns} for record in records]
