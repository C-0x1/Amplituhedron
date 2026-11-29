"""Experiment configurations, the task registry and the built-in experiment tasks.

A *task* is a function ``fn(config, rng, step_callback)``.  It either returns its outputs (a
dictionary) at once, or is a generator that yields after every unit of work and returns the outputs
at the end; the generator form is what lets a run be paused between units.  ``step_callback`` takes a
progress dictionary such as ``{"done": 3, "total": 10}``.  An entry ``"validation"`` in the outputs
is stored separately by the runner as the self-checks of the run.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Generator
from dataclasses import asdict, dataclass, field, fields
from fractions import Fraction
from typing import Any

import numpy as np

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.rng import random_positive_fraction
from amplituhedron.core.serialization import to_jsonable

__all__ = ["ExperimentConfig", "available_tasks", "get_task", "register_task", "unregister_task"]

StepCallback = Callable[[dict[str, Any]], None]
TaskFunction = Callable[["ExperimentConfig", np.random.Generator, StepCallback], Any]
TaskSteps = Generator[None, None, dict[str, Any]]

LIMIT_KEYS = ("max_seconds", "max_steps")
_TASKS: dict[str, TaskFunction] = {}


@dataclass
class ExperimentConfig:
    """Everything that determines an experiment.

    Parameters
    ----------
    name
        Human-readable label of the run.
    task
        Name of a registered task.
    parameters
        Task parameters (JSON-serialisable through :mod:`amplituhedron.core.serialization`).
    seed
        Seed of the random generator handed to the task.
    precision_digits
        Working precision for multi-precision steps.
    algorithm
        Variant of the task; ``"default"`` lets the task choose.
    limits
        Optional ``max_steps`` and ``max_seconds`` enforced by the runner.
    notes
        Free text; it does not influence the run.

    Examples
    --------
    >>> config = ExperimentConfig("census", "cell_census", {"k": 2, "n": 4})
    >>> config.validate().task
    'cell_census'
    >>> ExperimentConfig.from_dict(config.to_dict()) == config
    True
    """

    name: str
    task: str
    parameters: dict[str, Any] = field(default_factory=dict)
    seed: int = 12345
    precision_digits: int = 50
    algorithm: str = "default"
    limits: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def validate(self) -> ExperimentConfig:
        """Check every field and return the configuration itself.

        Raises
        ------
        ValidationError
            If a field is malformed or the task is not registered.
        """
        for label in ("name", "task", "algorithm"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"{label} must be a non-empty string, got {value!r}")
        if not isinstance(self.notes, str):
            raise ValidationError("notes must be a string")
        get_task(self.task)
        for label, minimum in (("seed", 0), ("precision_digits", 1)):
            value = getattr(self, label)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValidationError(f"{label} must be an integer >= {minimum}, got {value!r}")
        if not isinstance(self.parameters, dict) or not all(isinstance(key, str) for key in self.parameters):
            raise ValidationError("parameters must be a dictionary with string keys")
        to_jsonable(self.parameters)
        if not isinstance(self.limits, dict):
            raise ValidationError("limits must be a dictionary")
        for key, value in self.limits.items():
            if key not in LIMIT_KEYS:
                raise ValidationError(f"unknown limit {key!r}; choose from {list(LIMIT_KEYS)}")
            if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
                raise ValidationError(f"limit {key} must be a positive number, got {value!r}")
        return self

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary with deep copies of the mutable fields."""
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        """Inverse of :meth:`to_dict`; unknown keys are refused."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValidationError(f"unknown configuration keys: {unknown}")
        missing = sorted({"name", "task"} - set(data))
        if missing:
            raise ValidationError(f"missing configuration keys: {missing}")
        return cls(**copy.deepcopy(dict(data)))

    def config_hash(self) -> str:
        """SHA-256 of the fields that determine the outputs.

        ``name`` and ``notes`` are left out, so two runs with equal hashes ran the same task with
        the same parameters, seed, precision, algorithm and limits.

        Examples
        --------
        >>> a = ExperimentConfig("first", "cell_census", {"k": 2, "n": 4})
        >>> b = ExperimentConfig("second", "cell_census", {"n": 4, "k": 2}, notes="repeat")
        >>> a.config_hash() == b.config_hash(), len(a.config_hash())
        (True, 64)
        """
        payload = {
            "task": self.task,
            "parameters": self.parameters,
            "seed": self.seed,
            "precision_digits": self.precision_digits,
            "algorithm": self.algorithm,
            "limits": self.limits,
        }
        text = json.dumps(to_jsonable(payload), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def register_task(name: str, fn: TaskFunction, replace: bool = False) -> None:
    """Register ``fn(config, rng, step_callback)`` under ``name``.

    Examples
    --------
    >>> register_task("doc_constant", lambda config, rng, step: {"value": 1})
    >>> "doc_constant" in available_tasks()
    True
    >>> unregister_task("doc_constant")
    """
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("a task name must be a non-empty string")
    if not callable(fn):
        raise ValidationError("a task must be callable")
    if name in _TASKS and not replace:
        raise ValidationError(f"task {name!r} is already registered; pass replace=True to overwrite it")
    _TASKS[name] = fn


def unregister_task(name: str) -> None:
    """Remove a task (unknown names are ignored)."""
    _TASKS.pop(name, None)


def get_task(name: str) -> TaskFunction:
    """The task registered under ``name``.

    Raises
    ------
    ValidationError
        If no task has that name.
    """
    if name not in _TASKS:
        raise ValidationError(f"unknown task {name!r}; registered tasks: {available_tasks()}")
    return _TASKS[name]


def available_tasks() -> list[str]:
    """Sorted names of the registered tasks.

    Examples
    --------
    >>> [name for name in available_tasks() if name in ("cell_census", "sample_positivity")]
    ['cell_census', 'sample_positivity']
    """
    return sorted(_TASKS)


def _integer(config: ExperimentConfig, key: str, default: int | None = None, minimum: int = 1) -> int:
    value = config.parameters.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValidationError(f"task {config.task!r} needs an integer parameter {key} >= {minimum}")
    return value


def _cell_census(config: ExperimentConfig, rng: np.random.Generator, step: StepCallback) -> TaskSteps:
    """Count the positroid cells of the nonnegative Grassmannian of ``(k, n)`` by dimension."""
    from amplituhedron.positroids.enumeration import enumerate_cells

    k, n = _integer(config, "k"), _integer(config, "n", minimum=2)
    chunk = _integer(config, "chunk", default=8)
    if k >= n:
        raise ValidationError(f"cell_census needs 0 < k < n, got k={k}, n={n}")
    cells = enumerate_cells(k, n)
    counts = [0] * (k * (n - k) + 1)
    for index, cell in enumerate(cells, start=1):
        counts[cell.dimension()] += 1
        if index % chunk == 0 or index == len(cells):
            step({"done": index, "total": len(cells)})
            yield
    euler = sum((-1) ** d * c for d, c in enumerate(counts))
    return {
        "k": k,
        "n": n,
        "f_vector": counts,
        "total": len(cells),
        "euler_characteristic": euler,
        "status": "exact",
        "validation": {
            "euler_characteristic_is_one": euler == 1,
            "vertices_are_binomial": counts[0] == math.comb(n, k),
            "top_cell_is_unique": counts[-1] == 1,
        },
    }


def _sample_positivity(config: ExperimentConfig, rng: np.random.Generator, step: StepCallback) -> TaskSteps:
    """Sample points of the positive Grassmannian and classify each one exactly."""
    from amplituhedron.grassmannian.minors import maximal_minors
    from amplituhedron.grassmannian.positivity import Positivity, classify
    from amplituhedron.grassmannian.sampling import sample_positive

    k, n = _integer(config, "k"), _integer(config, "n", minimum=2)
    count = _integer(config, "count", default=20)
    method = "cauchy" if config.algorithm == "default" else config.algorithm
    counts = {kind.value: 0 for kind in Positivity}
    seeds: list[int] = []
    smallest: Fraction | None = None
    for index in range(1, count + 1):
        seed = int(rng.integers(0, 2**31 - 1))
        matrix = sample_positive(k, n, method, seed).matrix
        counts[classify(matrix).value] += 1
        low = min(abs(value) for value in maximal_minors(matrix).values())
        smallest = low if smallest is None else min(smallest, low)
        seeds.append(seed)
        step({"done": index, "total": count})
        yield
    return {
        "k": k,
        "n": n,
        "count": count,
        "method": method,
        "counts": counts,
        "smallest_minor": smallest,
        "sample_seeds": seeds,
        "status": "exact",
        "validation": {"all_totally_positive": counts[Positivity.TOTALLY_POSITIVE.value] == count},
    }


def _form_independence(config: ExperimentConfig, rng: np.random.Generator, step: StepCallback) -> TaskSteps:
    """Compare the canonical function of a cyclic polytope over all fan triangulations, exactly."""
    from amplituhedron.forms.amplituhedron_k1 import omega_k1
    from amplituhedron.tree.external_data import moment_curve_data, random_positive_data

    n, m = _integer(config, "n", default=6, minimum=3), _integer(config, "m", default=2)
    points = _integer(config, "points", default=5)
    if n < m + 2:
        raise ValidationError(f"form_independence needs n >= m + 2, got n={n}, m={m}")
    data = "moment" if config.algorithm == "default" else config.algorithm
    if data == "moment":
        Z = moment_curve_data(range(1, n + 1), m + 1)
    elif data == "cauchy":
        Z = random_positive_data(n, m + 1, int(rng.integers(0, 2**31 - 1)), "cauchy")
    else:
        raise ValidationError(f"form_independence knows the data 'moment' and 'cauchy', not {data!r}")
    worst, compared, skipped = Fraction(0), 0, 0
    for index in range(1, points + 1):
        weights = [random_positive_fraction(rng) for _ in range(n)]
        Y = [sum((w * row[j] for w, row in zip(weights, Z, strict=True)), Fraction(0)) for j in range(m + 1)]
        values: list[Fraction] = []
        for reference in range(1, n + 1):
            try:
                values.append(omega_k1(Y, Z, ref=reference).value)
            except DegeneracyError:
                skipped += 1
        compared += len(values)
        worst = max([worst, *(abs(value - values[0]) for value in values)])
        step({"done": index, "total": points})
        yield
    return {
        "n": n,
        "m": m,
        "points": points,
        "data": data,
        "values_compared": compared,
        "spurious_pole_skips": skipped,
        "max_discrepancy": worst,
        "status": "exact",
        "validation": {"independent_of_triangulation": worst == 0 and compared > 0},
    }


register_task("cell_census", _cell_census)
register_task("sample_positivity", _sample_positivity)
register_task("form_independence", _form_independence)
