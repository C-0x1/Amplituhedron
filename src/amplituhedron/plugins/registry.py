"""Plugin registry: discovery through entry points, loading from files or objects, and isolated failures.

Plugins are found in two ways. Installed packages advertise themselves in the entry point group
``amplituhedron.plugins``, which :func:`discover_plugins` reads. A single file can also be loaded
directly with :func:`load_plugin`. Whatever the route, a plugin is validated, given a
:class:`~amplituhedron.plugins.interface.PluginAPI`, and its registrations are rolled back when
its ``register`` function raises. One broken plugin therefore never disturbs the others, and every
outcome is kept for :func:`loaded_plugins`.

A plugin module may declare lowercase ``name`` and ``version`` attributes, or the uppercase
``NAME`` and ``VERSION`` used by the example plugin.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.plugins.interface import PluginAPI, PluginInfo, validate_plugin

__all__ = ["ENTRY_POINT_GROUP", "discover_plugins", "load_plugin", "loaded_plugins", "unload_all"]

__features__ = ("R53",)

ENTRY_POINT_GROUP = "amplituhedron.plugins"

_RECORDS: list[tuple[PluginInfo, PluginAPI | None]] = []
_MODULES: list[str] = []
_COUNTER = itertools.count(1)


def _failure(name: str, source: str, error: str) -> PluginInfo:
    info = PluginInfo(name=name, version="", source=source, status="failed", error=error)
    _RECORDS.append((info, None))
    return info


def _label(obj: object) -> str:
    """A readable name for an object that could not be validated as a plugin."""
    for attribute in ("name", "NAME", "__name__"):
        value = getattr(obj, attribute, None)
        if isinstance(value, str) and value:
            return value
    return type(obj).__name__


def _import_file(path: Path) -> Any:
    if not path.is_file():
        raise ValidationError(f"no plugin file at {path}")
    module_name = f"amplituhedron_plugin_{next(_COUNTER)}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValidationError(f"{path} is not a Python source file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    _MODULES.append(module_name)
    return module


def _as_plugin(obj: Any) -> Any:
    """Return ``obj`` if it has lowercase ``name`` and ``version``; else read NAME and VERSION."""
    if hasattr(obj, "name") and hasattr(obj, "version"):
        return obj
    return SimpleNamespace(
        name=getattr(obj, "NAME", None),
        version=getattr(obj, "VERSION", None),
        register=getattr(obj, "register", None),
    )


def load_plugin(obj_or_path: object, source: str | None = None) -> PluginInfo:
    """Load one plugin from a plugin object, a module, or a path to a Python file.

    Failures never propagate. They are returned as a ``failed`` :class:`PluginInfo` whose ``error`` says
    what went wrong, and they remain visible in :func:`loaded_plugins`. Any registrations the plugin made
    before failing are rolled back.
    """
    if isinstance(obj_or_path, (str, Path)):
        path = Path(obj_or_path)
        source = source or f"file:{path.resolve()}"
        try:
            obj: object = _import_file(path)
        except Exception as exc:
            return _failure(path.stem, source, f"{type(exc).__name__}: {exc}")
    else:
        obj = obj_or_path
        source = source or f"object:{type(obj).__qualname__}"

    plugin = _as_plugin(obj)
    try:
        name, version = validate_plugin(plugin)
    except ValidationError as exc:
        return _failure(_label(obj), source, str(exc))

    if any(info.name == name and info.status == "loaded" for info, _ in _RECORDS):
        return _failure(name, source, f"a plugin named {name!r} is already loaded")

    api = PluginAPI(name)
    try:
        plugin.register(api)
    except Exception as exc:
        api.rollback()
        info = PluginInfo(name, version, source, "failed", f"{type(exc).__name__}: {exc}", ())
    else:
        info = PluginInfo(name, version, source, "loaded", None, tuple(api.registered))
    _RECORDS.append((info, api if info.status == "loaded" else None))
    return info


def discover_plugins() -> list[PluginInfo]:
    """Load every plugin advertised in the ``amplituhedron.plugins`` entry point group.

    Entry points that were already loaded are reported again without being registered twice. An entry
    point that cannot be imported is reported as failed and does not stop discovery.
    """
    infos: list[PluginInfo] = []
    for entry in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        source = f"entry-point:{entry.name}={entry.value}"
        existing = [info for info, _ in _RECORDS if info.source == source and info.status == "loaded"]
        if existing:
            infos.extend(existing)
            continue
        try:
            obj = entry.load()
        except Exception as exc:
            infos.append(_failure(entry.name, source, f"{type(exc).__name__}: {exc}"))
            continue
        infos.append(load_plugin(obj, source=source))
    return infos


def loaded_plugins() -> list[PluginInfo]:
    """Every plugin load attempt since the last :func:`unload_all`, in order, including failures."""
    return [info for info, _ in _RECORDS]


def unload_all() -> None:
    """Roll back every loaded plugin's registrations and forget all load attempts.

    Modules that were imported from files are removed from :mod:`sys.modules` as well.
    """
    for _info, api in reversed(_RECORDS):
        if api is not None:
            api.rollback()
    _RECORDS.clear()
    for module_name in _MODULES:
        sys.modules.pop(module_name, None)
    _MODULES.clear()
