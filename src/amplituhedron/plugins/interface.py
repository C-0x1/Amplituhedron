"""Plugin interface: the API object a plugin receives, its rollback log, and the plugin protocol.

A plugin is any object with a ``name``, a ``version`` and a callable ``register(api)``.
``register`` receives a :class:`PluginAPI`. Every call on it is recorded, so
:meth:`PluginAPI.rollback` can undo the registrations of a plugin that failed half way.

The API forwards to the existing registries (numerical cross-validation, experiment tasks,
the benchmark suite and the figure catalogue). A plugin's methods therefore behave exactly
like built-in ones. Tools for the AI layer are held by the API until the tool registry exists.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments import benchmarks, config
from amplituhedron.numerical import crossval
from amplituhedron.viz import figures

__all__ = ["PARAMETERIZATIONS", "Plugin", "PluginAPI", "PluginInfo", "validate_plugin"]

PARAMETERIZATIONS: dict[str, Callable[..., Any]] = {}

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")


@runtime_checkable
class Plugin(Protocol):
    """What a plugin object must provide: a name, a version and ``register(api)``."""

    name: str
    version: str

    def register(self, api: PluginAPI) -> None:
        """Add the plugin's methods, tasks, benchmarks, figures, tools and parameterizations via ``api``."""
        ...


@dataclass(frozen=True)
class PluginInfo:
    """The outcome of loading one plugin: where it came from, whether it loaded, and what it registered."""

    name: str
    version: str
    source: str
    status: str
    error: str | None = None
    registered: tuple[str, ...] = ()


@dataclass
class PluginAPI:
    """The registration surface offered to one plugin.

    Every successful registration appends an undo action, so :meth:`rollback` leaves the registries as they
    were before the plugin ran.  Names are checked by the underlying registries, which reject duplicates.
    """

    plugin_name: str
    registered: list[str] = field(default_factory=list)
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    _undo: list[Callable[[], None]] = field(default_factory=list, repr=False)

    def _record(self, label: str, undo: Callable[[], None]) -> None:
        self.registered.append(label)
        self._undo.append(undo)

    def add_method(self, task: str, name: str, fn: Callable[..., Any], exact: bool = True) -> None:
        """Register an algorithm for ``task`` with the numerical cross-validation registry."""
        crossval.register_method(task, name, fn, exact=exact)
        self._record(f"method:{task}/{name}", lambda: crossval.unregister_method(task, name))

    def add_task(self, name: str, fn: config.TaskFunction) -> None:
        """Register an experiment task that runs under :class:`ExperimentRunner`."""
        config.register_task(name, fn, replace=False)
        self._record(f"task:{name}", lambda: config.unregister_task(name))

    def add_benchmark(
        self,
        name: str,
        compute: Callable[[], Any],
        kind: str = "exact",
        tolerance: float = 0.0,
        description: str = "",
    ) -> None:
        """Add a benchmark to the regression suite."""
        benchmarks.register_benchmark(name, compute, kind=kind, tolerance=tolerance, description=description)
        self._record(f"benchmark:{name}", lambda: benchmarks.unregister_benchmark(name))

    def add_figure(
        self,
        id: str,
        title: str,
        caption: str,
        alt: str,
        make: Callable[[], Any],
    ) -> None:
        """Register a figure built by the zero-argument function ``make``."""
        figures.figure(id, title, caption, alt)(make)
        self._record(f"figure:{id}", lambda: figures.unregister(id))

    def add_tool(
        self,
        name: str,
        description: str,
        fn: Callable[..., Any],
        schema: dict[str, Any] | None = None,
    ) -> None:
        """Hold a tool for the AI layer until the tool registry takes it over."""
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValidationError(f"a tool name must be a simple identifier, got {name!r}")
        if name in self.tools:
            raise ValidationError(f"tool {name!r} is already declared by plugin {self.plugin_name!r}")
        if not callable(fn):
            raise ValidationError("a tool must be callable")
        self.tools[name] = {"description": description, "fn": fn, "schema": dict(schema or {})}
        self._record(f"tool:{name}", _discard(self.tools, name))

    def add_parameterization(self, name: str, fn: Callable[..., Any]) -> None:
        """Register a named parameterization (a function from a point to a configuration)."""
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValidationError(f"a parameterization name must be a simple identifier, got {name!r}")
        if name in PARAMETERIZATIONS:
            raise ValidationError(f"parameterization {name!r} is already registered")
        if not callable(fn):
            raise ValidationError("a parameterization must be callable")
        PARAMETERIZATIONS[name] = fn
        self._record(f"parameterization:{name}", _discard(PARAMETERIZATIONS, name))

    def rollback(self) -> None:
        """Undo every registration made through this API, newest first.

        Undo actions are best effort: one that fails does not stop the others.
        """
        while self._undo:
            undo = self._undo.pop()
            with suppress(Exception):
                undo()
        self.registered.clear()
        self.tools.clear()


def _discard(store: dict[str, Any], key: str) -> Callable[[], None]:
    """An undo action that removes ``key`` from ``store`` if it is still there."""

    def undo() -> None:
        store.pop(key, None)

    return undo


def validate_plugin(obj: object) -> tuple[str, str]:
    """Check that ``obj`` has a valid name, version and callable ``register``, and return ``(name, version)``.

    Raises
    ------
    ValidationError
        If the name or version is missing or malformed, or ``register`` is not callable.
    """
    register = getattr(obj, "register", None)
    if not callable(register):
        raise ValidationError("a plugin must provide a callable register(api)")
    name = getattr(obj, "name", None)
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValidationError(f"a plugin name must be a simple identifier, got {name!r}")
    version = getattr(obj, "version", None)
    if not isinstance(version, str) or not version.strip():
        raise ValidationError(f"plugin {name!r} must declare a non-empty string version")
    return name, version
