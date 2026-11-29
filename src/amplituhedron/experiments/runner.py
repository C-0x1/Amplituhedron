"""The experiment runner: reproducible, pausable runs that end in a complete record.

A run draws all its randomness from one generator seeded by the configuration, and advances in the
units of work that its task yields.  Pausing between units therefore never changes the outputs.
"""

from __future__ import annotations

import inspect
import platform
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from typing import Any, Protocol

from amplituhedron import __version__
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.experiments.config import ExperimentConfig, get_task

__all__ = ["STATES", "ExperimentRecord", "ExperimentRunner"]
__features__ = ("R38",)

STATES = ("idle", "running", "paused", "done", "failed")
_PACKAGES = ("numpy", "scipy", "sympy", "mpmath", "networkx")


class RecordStore(Protocol):
    """Anything that can keep a finished record (for example the experiment registry)."""

    def add(self, record: ExperimentRecord) -> Any: ...


@dataclass
class ExperimentRecord:
    """The complete account of one run.

    Parameters
    ----------
    id
        Random identifier (UUID4, hexadecimal).
    config
        The configuration that was run.
    started, finished
        ISO-8601 timestamps in UTC; ``finished`` is ``None`` while the run is unfinished.
    duration
        Seconds spent inside the task (time spent paused is not counted).
    outputs
        What the task returned, or ``{"error": ...}`` for a failed run.
    validation
        Self-checks reported by the task.
    environment
        Interpreter, platform and package versions.
    status
        One of ``idle``, ``running``, ``paused``, ``done``, ``failed``.
    artifacts
        Paths of files that belong to the run.
    """

    id: str
    config: ExperimentConfig
    started: str | None
    finished: str | None
    duration: float
    outputs: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    status: str = "idle"
    artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary; :func:`amplituhedron.core.serialization.dumps` turns it into JSON."""
        return {
            "id": self.id,
            "config": self.config.to_dict(),
            "started": self.started,
            "finished": self.finished,
            "duration": self.duration,
            "outputs": dict(self.outputs),
            "validation": dict(self.validation),
            "environment": dict(self.environment),
            "status": self.status,
            "artifacts": list(self.artifacts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentRecord:
        """Inverse of :meth:`to_dict`."""
        missing = sorted({"id", "config", "status"} - set(data))
        if missing:
            raise ValidationError(f"missing record keys: {missing}")
        return cls(
            id=str(data["id"]),
            config=ExperimentConfig.from_dict(data["config"]),
            started=data.get("started"),
            finished=data.get("finished"),
            duration=float(data.get("duration", 0.0)),
            outputs=dict(data.get("outputs", {})),
            validation=dict(data.get("validation", {})),
            environment=dict(data.get("environment", {})),
            status=str(data["status"]),
            artifacts=list(data.get("artifacts", [])),
        )


def _environment() -> dict[str, Any]:
    versions: dict[str, Any] = {"amplituhedron": __version__}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ExperimentRunner:
    """Run one configuration, in one go or step by step.

    Parameters
    ----------
    config
        The experiment to run; it is validated at once.
    registry
        Optional store with an ``add(record)`` method; the finished record (``done`` or ``failed``)
        is added to it.

    Notes
    -----
    An exception inside the task does not propagate: the run ends in the state ``failed`` and the
    record keeps the error message in ``outputs["error"]``.

    Examples
    --------
    >>> runner = ExperimentRunner(ExperimentConfig("census", "cell_census", {"k": 2, "n": 4}))
    >>> record = runner.run()
    >>> record.status, record.outputs["f_vector"]
    ('done', [6, 12, 10, 4, 1])
    """

    def __init__(self, config: ExperimentConfig, registry: RecordStore | None = None) -> None:
        self.config = config.validate()
        self.registry = registry
        self.state = "idle"
        self.steps = 0
        self.progress: dict[str, Any] = {}
        self._id = uuid.uuid4().hex
        self._started: str | None = None
        self._finished: str | None = None
        self._duration = 0.0
        self._outputs: dict[str, Any] = {}
        self._validation: dict[str, Any] = {}
        self._environment = _environment()
        self._artifacts: list[str] = []
        self._work: Any = None
        self._listeners: list[Callable[[ExperimentRunner], None]] = []

    def add_listener(self, listener: Callable[[ExperimentRunner], None]) -> None:
        """Call ``listener(runner)`` after every step; a listener may call :meth:`pause`."""
        self._listeners.append(listener)

    def add_artifact(self, path: Any) -> None:
        """Attach the path of a file produced for this run."""
        self._artifacts.append(str(path))

    def _progress(self, info: dict[str, Any]) -> None:
        self.progress = dict(info)

    def _finish(self, state: str, outputs: dict[str, Any]) -> None:
        self._validation = dict(outputs.pop("validation", {}) or {})
        self._outputs = outputs
        self._finished = _now()
        self.state = state
        self._work = None
        if self.registry is not None:
            self.registry.add(self.result)

    def _fail(self, message: str) -> None:
        if inspect.isgenerator(self._work):
            self._work.close()
        self._finish("failed", {"error": message})

    def _complete(self, outputs: Any) -> None:
        if isinstance(outputs, dict):
            self._finish("done", dict(outputs))
        else:
            self._fail(f"the task returned {type(outputs).__name__}, not a dictionary of outputs")

    def _check_limits(self) -> None:
        limits = self.config.limits
        if "max_steps" in limits and self.steps >= limits["max_steps"]:
            self._fail(f"step limit reached after {self.steps} steps")
        elif "max_seconds" in limits and self._duration >= limits["max_seconds"]:
            self._fail(f"time limit reached after {self._duration:.3f} seconds")

    def step(self) -> str:
        """Advance by one unit of work and return the state.

        The first call starts the run.  A finished run is left untouched.

        Raises
        ------
        ValidationError
            If the run is paused; call :meth:`resume` first.
        """
        if self.state in ("done", "failed"):
            return self.state
        if self.state == "paused":
            raise ValidationError("the run is paused; call resume() before stepping")
        clock = time.perf_counter()
        try:
            if self.state == "idle":
                self.state = "running"
                self._started = _now()
                task = get_task(self.config.task)
                self._work = task(self.config, make_rng(self.config.seed), self._progress)
            if inspect.isgenerator(self._work):
                try:
                    next(self._work)
                    finished, outputs = False, None
                except StopIteration as stop:
                    finished, outputs = True, stop.value
            else:
                finished, outputs = True, self._work
        except Exception as exc:
            self._duration += time.perf_counter() - clock
            self._fail(f"{type(exc).__name__}: {exc}")
        else:
            self._duration += time.perf_counter() - clock
            self.steps += 1
            if finished:
                self._complete(outputs)
            else:
                self._check_limits()
        for listener in list(self._listeners):
            listener(self)
        return self.state

    def run(self) -> ExperimentRecord:
        """Step until the run is done, has failed or is paused by a listener; return the record."""
        if self.state == "paused":
            raise ValidationError("the run is paused; call resume() to continue it")
        while self.step() == "running":
            pass
        return self.result

    def pause(self) -> None:
        """Pause a running experiment between two units of work."""
        if self.state != "running":
            raise ValidationError(f"only a running experiment can be paused; the state is {self.state!r}")
        self.state = "paused"

    def resume(self, finish: bool = True) -> ExperimentRecord:
        """Leave the paused state; with ``finish`` the run then continues to its end."""
        if self.state != "paused":
            raise ValidationError(f"only a paused experiment can be resumed; the state is {self.state!r}")
        self.state = "running"
        return self.run() if finish else self.result

    @property
    def result(self) -> ExperimentRecord:
        """The record of the run as it stands (complete once the state is ``done`` or ``failed``)."""
        return ExperimentRecord(
            id=self._id,
            config=self.config,
            started=self._started,
            finished=self._finished,
            duration=self._duration,
            outputs=dict(self._outputs),
            validation=dict(self._validation),
            environment=dict(self._environment),
            status=self.state,
            artifacts=list(self._artifacts),
        )
