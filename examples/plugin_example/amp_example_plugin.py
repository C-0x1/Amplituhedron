"""Example Amplituhedron plugin: a Laplace-expansion determinant and a task that cross-checks it.

Installing the package in this folder advertises the module under the entry point group
``amplituhedron.plugins``, so :func:`amplituhedron.plugins.registry.discover_plugins` finds it.
Loading the file directly with :func:`amplituhedron.plugins.registry.load_plugin` works as well.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any

from amplituhedron.numerical.crossval import cross_validate

if TYPE_CHECKING:
    from amplituhedron.plugins.interface import PluginAPI

NAME = "amp-example"
VERSION = "0.1.0"

__all__ = ["NAME", "VERSION", "laplace_determinant", "register"]


def _expand(rows: list[list[Any]]) -> Any:
    if len(rows) == 1:
        return rows[0][0]
    total: Any = 0
    for column, entry in enumerate(rows[0]):
        if entry == 0:
            continue
        minor = [row[:column] + row[column + 1 :] for row in rows[1:]]
        term = entry * _expand(minor)
        total = total + term if column % 2 == 0 else total - term
    return total


def laplace_determinant(matrix: Any) -> Any:
    """Determinant by cofactor expansion along the first row; exact for integer and rational entries."""
    rows = [list(row) for row in matrix]
    size = len(rows)
    if size == 0:
        return 1
    if any(len(row) != size for row in rows):
        raise ValueError("the determinant needs a square matrix")
    if not all(isinstance(entry, numbers.Rational) for row in rows for entry in row):
        raise TypeError("the Laplace expansion needs integer or rational entries")
    return _expand(rows)


def _laplace_check(config: Any, rng: Any, step: Any) -> dict[str, Any]:
    size = int(config.parameters.get("size", 3))
    if not 1 <= size <= 6:
        raise ValueError("size must be between 1 and 6")
    matrix = rng.integers(-5, 6, size=(size, size)).tolist()
    report = cross_validate("det", matrix)
    return {
        "size": size,
        "matrix": matrix,
        "agree": report.value["agree"],
        "methods": report.value["methods"],
    }


def register(api: PluginAPI) -> None:
    """Add the ``laplace`` determinant and the ``laplace-check`` experiment task."""
    api.add_method("det", "laplace", laplace_determinant, exact=True)
    api.add_task("laplace-check", _laplace_check)
