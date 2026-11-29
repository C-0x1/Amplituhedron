"""Lazy discovery of public names so that new modules are stitched in automatically.

Every subpackage ``__init__`` calls :func:`attach`.  A module becomes part of the public
API the moment its file exists and declares a literal ``__all__``; nothing else has to be edited.
"""

from __future__ import annotations

import ast
import importlib
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path
from typing import Any

__all__ = ["attach", "iter_module_files", "scan_literal"]


def scan_literal(path: Path, name: str) -> list[str]:
    """Return the literal list or tuple assigned to *name* at module level, without importing."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            try:
                value = ast.literal_eval(node.value)  # type: ignore[attr-defined]
            except ValueError:
                return []
            return [str(v) for v in value]
    return []


def iter_module_files(package_dir: Path) -> Iterable[Path]:
    """Yield the public module files (``name.py``, not starting with ``_``) of a package directory."""
    for path in sorted(package_dir.glob("*.py")):
        if not path.name.startswith("_"):
            yield path


@cache
def _index(package_name: str, also: tuple[str, ...]) -> dict[str, str]:
    package = importlib.import_module(package_name)
    index: dict[str, str] = {}
    roots = [(package_name, Path(p)) for p in package.__path__]
    roots += [(f"{package_name}.{sub}", Path(p) / sub) for sub in also for p in package.__path__]
    for prefix, folder in roots:
        if not folder.is_dir():
            continue
        for path in iter_module_files(folder):
            for public in scan_literal(path, "__all__"):
                index.setdefault(public, f"{prefix}.{path.stem}")
    return index


def attach(
    package_name: str, also: tuple[str, ...] = ()
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Create ``__getattr__`` and ``__dir__`` for a package.

    Parameters
    ----------
    package_name
        Dotted name of the package (pass ``__name__``).
    also
        Names of subpackages whose public names are re-exported as well.

    Returns
    -------
    tuple
        The pair ``(__getattr__, __dir__)`` to assign at package level.
    """

    def __getattr__(name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        index = _index(package_name, also)
        if name in index:
            return getattr(importlib.import_module(index[name]), name)
        try:
            return importlib.import_module(f"{package_name}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{package_name}.{name}":
                raise
            raise AttributeError(f"module {package_name!r} has no attribute {name!r}") from None

    def __dir__() -> list[str]:
        package = importlib.import_module(package_name)
        children = {p.stem for d in package.__path__ for p in Path(d).iterdir() if not p.name.startswith("_")}
        return sorted(set(_index(package_name, also)) | children)

    return __getattr__, __dir__
