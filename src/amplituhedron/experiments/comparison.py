"""Comparison of registered algorithms: time, peak memory and error of each method, and scaling tables."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.types import to_float
from amplituhedron.hpc.profiling import profile
from amplituhedron.numerical.crossval import get_method, methods

__all__ = ["compare_algorithms", "comparison_table", "scaling_comparison"]
__features__ = ("R51",)

METRICS = ("time", "memory", "error")
_CAUGHT = (Exception,)


def _error(value: Any, reference: Any) -> float | None:
    """Absolute difference from the reference answer; ``0.0`` for equal answers, ``None`` if not numeric."""
    if value == reference:
        return 0.0
    try:
        return float(abs(to_float(value) - to_float(reference)))
    except (TypeError, ValueError):
        try:
            return float(abs(value - reference))
        except _CAUGHT:
            return None


def compare_algorithms(
    task: str, inputs: Sequence[Any], metrics: Sequence[str] = METRICS
) -> list[dict[str, Any]]:
    """Run every method registered for ``task`` on ``inputs`` and tabulate what was requested.

    The reference answer is the value of the first exact method that succeeds (or, failing that, the
    first method that succeeds).  Each row has ``method``, ``exact``, ``value``, and for the requested
    metrics ``time_seconds``, ``peak_bytes`` and ``error``.  A method that raises is listed with its
    ``failure`` message and no value.

    Parameters
    ----------
    task
        A task of :mod:`amplituhedron.numerical.crossval`, for example ``"det"``.
    inputs
        Positional arguments passed to every method.
    metrics
        Any of ``"time"``, ``"memory"``, ``"error"``.

    Examples
    --------
    >>> rows = compare_algorithms("det", ([[2, 1], [1, 3]],), metrics=("time", "error"))
    >>> sorted(r["method"] for r in rows)[0], max(r["error"] for r in rows) < 1e-12
    ('bareiss', True)
    """
    unknown = sorted(set(metrics) - set(METRICS))
    if unknown:
        raise ValidationError(f"unknown metrics {unknown}; choose from {list(METRICS)}")
    names = methods(task)
    outcomes: list[dict[str, Any]] = []
    for name in names:
        fn, exact = get_method(task, name)
        row: dict[str, Any] = {"method": name, "exact": exact}
        with profile() as measured:
            try:
                value = fn(*inputs)
            except _CAUGHT as exc:
                row["failure"] = f"{type(exc).__name__}: {exc}"
                value = None
        row["value"] = None if "failure" in row else str(value)
        row["_raw"] = value
        row["_time"] = measured.wall_seconds
        row["_memory"] = measured.peak_bytes
        outcomes.append(row)
    succeeded = [row for row in outcomes if "failure" not in row]
    exact_first = [row for row in succeeded if row["exact"]]
    candidates = exact_first or succeeded
    reference = candidates[0] if candidates else None
    rows: list[dict[str, Any]] = []
    for row in outcomes:
        out: dict[str, Any] = {key: value for key, value in row.items() if not key.startswith("_")}
        if "time" in metrics:
            out["time_seconds"] = row["_time"]
        if "memory" in metrics:
            out["peak_bytes"] = row["_memory"]
        if "error" in metrics:
            out["error"] = (
                None if reference is None or "failure" in row else _error(row["_raw"], reference["_raw"])
            )
        rows.append(out)
    return rows


def _default_inputs(size: int) -> tuple[Any, ...]:
    rng = make_rng(size)
    return ([[int(x) for x in row] for row in rng.integers(-9, 10, size=(size, size))],)


def scaling_comparison(
    task: str,
    sizes: Sequence[int],
    make_inputs: Callable[[int], Sequence[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Time every method of ``task`` at each size; one row per method and size.

    The default inputs are a random integer square matrix of the given size, which suits ``"det"``.
    Other tasks need ``make_inputs(size)`` returning the positional arguments.

    Raises
    ------
    ValidationError
        If the task has no default inputs and ``make_inputs`` is not given, or a size is below 1.

    Examples
    --------
    >>> rows = scaling_comparison("det", [2, 3])
    >>> sorted({r["size"] for r in rows}), len(rows) == 2 * len(methods("det"))
    ([2, 3], True)
    """
    if make_inputs is None and task != "det":
        raise ValidationError(f"scaling_comparison needs make_inputs for the task {task!r}")
    builder = make_inputs or _default_inputs
    rows: list[dict[str, Any]] = []
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValidationError(f"sizes must be positive integers, got {size!r}")
        for row in compare_algorithms(task, tuple(builder(size)), metrics=("time", "memory")):
            rows.append(
                {
                    "method": row["method"],
                    "size": size,
                    "time_seconds": row["time_seconds"],
                    "peak_bytes": row["peak_bytes"],
                    "failure": row.get("failure"),
                }
            )
    return rows


def comparison_table(rows: Sequence[dict[str, Any]]) -> str:
    """A Markdown table of the rows, with one column per key in order of first appearance.

    Floats are shown with four significant figures; a missing entry is shown as ``-``.

    Examples
    --------
    >>> print(comparison_table([{"method": "a", "time_seconds": 0.00123456}]))
    | method | time_seconds |
    | --- | --- |
    | a | 0.001235 |
    """
    if not rows:
        return "_no rows_"
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    def cell(value: Any) -> str:
        if value is None:
            return "-"
        text = f"{value:.4g}" if isinstance(value, float) else str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(cell(row.get(column)) for column in columns) + " |")
    return "\n".join(lines)
