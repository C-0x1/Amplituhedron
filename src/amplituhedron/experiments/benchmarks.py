"""Regression baselines: stored values for exact, numeric and timing benchmarks, and the checking suite.

A baseline is a JSON file ``<directory>/<name>.json`` holding the recorded value, its kind and a
tolerance.  Exact values must match; numeric values must agree within the relative tolerance; timing
values only ever produce warnings, because wall-clock times depend on the machine.
"""

from __future__ import annotations

import datetime
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from amplituhedron.core.errors import AmplituhedronError, ValidationError
from amplituhedron.core.serialization import dumps, load_json, save_json
from amplituhedron.core.status import Provenance, Result, Status

__all__ = [
    "BENCHMARK_KINDS",
    "check_baseline",
    "record_baseline",
    "register_benchmark",
    "run_regression_suite",
    "unregister_benchmark",
    "write_report",
]
__features__ = ("R54",)

BENCHMARK_KINDS = ("exact", "numeric", "timing")
DEFAULT_DIRECTORY = "benchmarks"
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_CAUGHT = (AmplituhedronError, ArithmeticError, ValueError, TypeError)


def _path(name: str, directory: str | Path | None) -> Path:
    if not isinstance(name, str) or not _NAME.match(name) or name in (".", ".."):
        raise ValidationError(f"a baseline name uses letters, digits, '_', '-' and '.', got {name!r}")
    return Path(directory or DEFAULT_DIRECTORY) / f"{name}.json"


def record_baseline(
    name: str,
    value: Any,
    kind: str = "exact",
    tolerance: float = 0.0,
    directory: str | Path | None = None,
) -> Path:
    """Store ``value`` as the baseline ``name``, replacing any earlier one.

    Parameters
    ----------
    name
        File-safe name of the benchmark.
    value
        The value to store (exact numbers, arrays and other serialisable values).
    kind
        ``"exact"``, ``"numeric"`` or ``"timing"``.
    tolerance
        Relative tolerance for numeric values, or the allowed relative slowdown for timings.
    directory
        Folder of the baselines (``benchmarks`` in the working directory by default).

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with tempfile.TemporaryDirectory() as d:
    ...     path = record_baseline("doc_value", Fraction(3, 7), directory=d)
    ...     path.name
    'doc_value.json'
    """
    if kind not in BENCHMARK_KINDS:
        raise ValidationError(f"kind must be one of {BENCHMARK_KINDS}, got {kind!r}")
    if isinstance(tolerance, bool) or not isinstance(tolerance, int | float) or tolerance < 0:
        raise ValidationError(f"tolerance must be a non-negative number, got {tolerance!r}")
    path = _path(name, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = {
        "name": name,
        "kind": kind,
        "tolerance": float(tolerance),
        "value": value,
        "recorded": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    save_json(stored, path)
    return path


def _same(a: Any, b: Any) -> bool:
    return dumps(a, indent=None) == dumps(b, indent=None)


def check_baseline(name: str, value: Any, directory: str | Path | None = None) -> dict[str, Any]:
    """Compare ``value`` with the stored baseline ``name``.

    Returns a dictionary with ``passed`` (``True``, ``False``, or ``None`` when no baseline is stored),
    ``kind``, ``expected``, ``actual``, ``tolerance`` and ``warning`` (a message or ``None``).  Timing
    baselines never fail: a slowdown beyond the tolerance is reported as a warning.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as d:
    ...     _ = record_baseline("doc_exact", 13, directory=d)
    ...     check_baseline("doc_exact", 14, directory=d)["passed"]
    False
    """
    path = _path(name, directory)
    if not path.is_file():
        return {"name": name, "passed": None, "kind": None, "reason": "no stored baseline", "warning": None}
    stored = load_json(path)
    kind, tolerance, expected = stored["kind"], float(stored["tolerance"]), stored["value"]
    warning = None
    if kind == "exact":
        passed = _same(value, expected)
    elif kind == "numeric":
        difference = abs(float(value) - float(expected))
        passed = difference <= tolerance * max(1.0, abs(float(expected)))
    else:
        passed = True
        if float(value) > float(expected) * (1.0 + tolerance):
            warning = f"{name} took {float(value):.4g} s, more than {1 + tolerance:g} x the baseline"
    return {
        "name": name,
        "passed": bool(passed),
        "kind": kind,
        "expected": expected,
        "actual": value,
        "tolerance": tolerance,
        "warning": warning,
        "reason": None,
    }


@dataclass(frozen=True)
class Benchmark:
    """A named computation whose value is checked against its stored baseline."""

    name: str
    compute: Callable[[], Any]
    kind: str
    tolerance: float
    description: str


_BENCHMARKS: dict[str, Benchmark] = {}


def register_benchmark(
    name: str,
    compute: Callable[[], Any],
    kind: str = "exact",
    tolerance: float = 0.0,
    description: str = "",
) -> None:
    """Add a benchmark to the regression suite; ``compute()`` takes no arguments and returns its value.

    Examples
    --------
    >>> register_benchmark("doc_three", lambda: 3, description="a constant")
    >>> "doc_three" in run_regression_suite(directory="/nonexistent-doc-dir").value["names"]
    True
    >>> _BENCHMARKS.pop("doc_three") is not None
    True
    """
    if kind not in BENCHMARK_KINDS:
        raise ValidationError(f"kind must be one of {BENCHMARK_KINDS}, got {kind!r}")
    _path(name, None)
    if name in _BENCHMARKS:
        raise ValidationError(f"a benchmark named {name!r} is already registered")
    _BENCHMARKS[name] = Benchmark(name, compute, kind, float(tolerance), description)


def _physics_f_vector() -> Any:
    from amplituhedron.positroids.enumeration import f_vector

    return f_vector(2, 4)


def _physics_euler() -> Any:
    from amplituhedron.positroids.enumeration import euler_characteristic

    return euler_characteristic(3, 6)


def _physics_canonical() -> Any:
    from amplituhedron.forms.polytope import canonical_function

    return canonical_function((15, 40, 130), [[1, t, t * t] for t in range(5)])


def _physics_fan_independence() -> Any:
    from amplituhedron.forms.amplituhedron_k1 import omega_k1
    from amplituhedron.tree.external_data import moment_curve_data

    Z = moment_curve_data(range(1, 7), 4)
    Y = [1, Fraction(1, 3), Fraction(1, 9), Fraction(1, 27)]
    return omega_k1(Y, Z, ref=1).value == omega_k1(Y, Z, ref=3).value


def _timing_cell_census() -> float:
    from amplituhedron.positroids.enumeration import f_vector

    start = time.perf_counter()
    f_vector(2, 6)
    return time.perf_counter() - start


def _register_builtin() -> None:
    register_benchmark("physics_f_vector_G24", _physics_f_vector, description="f-vector of Gr>=0(2,4)")
    register_benchmark("physics_euler_G36", _physics_euler, description="Euler characteristic of Gr>=0(3,6)")
    register_benchmark(
        "physics_canonical_polytope",
        _physics_canonical,
        description="canonical function of a cyclic polytope at a point",
    )
    register_benchmark(
        "physics_fan_independence",
        _physics_fan_independence,
        description="canonical function independent of the fan reference vertex",
    )
    register_benchmark(
        "timing_cell_census_G26",
        _timing_cell_census,
        kind="timing",
        tolerance=2.0,
        description="seconds to enumerate the cells of Gr>=0(2,6)",
    )


_register_builtin()


def unregister_benchmark(name: str) -> None:
    """Remove a benchmark from the regression suite (unknown names are ignored)."""
    _BENCHMARKS.pop(name, None)


def run_regression_suite(directory: str | Path | None = None) -> Result[dict[str, Any]]:
    """Compute every registered benchmark and check it against its stored baseline, if one exists.

    The result value holds ``passed`` (no exact or numeric failure, and no error), ``names``,
    ``results`` (one dictionary per benchmark), ``failed``, ``warnings`` and ``unrecorded``.  The status
    is ``exact`` when only exact benchmarks ran and ``numeric`` when a timing benchmark ran as well.

    Examples
    --------
    >>> report = run_regression_suite(directory="/nonexistent-doc-dir")
    >>> report.value["passed"], report.status.value
    (True, 'numeric')
    """
    results: list[dict[str, Any]] = []
    for bench in _BENCHMARKS.values():
        try:
            value = bench.compute()
        except _CAUGHT as exc:
            results.append({"name": bench.name, "passed": False, "kind": bench.kind, "reason": str(exc)})
            continue
        check = check_baseline(bench.name, value, directory)
        if check["passed"] is None:
            check = {**check, "kind": bench.kind, "actual": value, "passed": None}
        results.append({**check, "description": bench.description})
    failed = [r["name"] for r in results if r["passed"] is False]
    warnings = [r["warning"] for r in results if r.get("warning")]
    unrecorded = [r["name"] for r in results if r["passed"] is None]
    kinds = {_BENCHMARKS[r["name"]].kind for r in results}
    value = {
        "passed": not failed,
        "names": list(_BENCHMARKS),
        "results": results,
        "failed": failed,
        "warnings": warnings,
        "unrecorded": unrecorded,
    }
    status = Status.NUMERIC if "timing" in kinds or "numeric" in kinds else Status.EXACT
    return Result(value, Provenance(status, "regression suite of registered benchmarks and stored baselines"))


def _cell(value: Any) -> str:
    text = "-" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def write_report(path: str | Path, directory: str | Path | None = None) -> Path:
    """Run the suite and write a Markdown report to ``path``; return the path.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = write_report(pathlib.Path(d) / "report.md", directory=d)
    ...     out.read_text().startswith("# Regression report")
    True
    """
    report = run_regression_suite(directory).value
    lines = [
        "# Regression report",
        "",
        f"Overall: {'passed' if report['passed'] else 'FAILED'}.",
        "",
        "| benchmark | kind | outcome | expected | actual |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["results"]:
        if row["passed"] is None:
            outcome = "unrecorded"
        elif row["passed"] is False:
            outcome = "FAILED"
        else:
            outcome = "passed"
        lines.append(
            f"| {_cell(row['name'])} | {_cell(row.get('kind'))} | {outcome} | "
            f"{_cell(row.get('expected'))} | {_cell(row.get('actual'))} |"
        )
    if report["warnings"]:
        lines += ["", "Warnings:", ""] + [f"- {_cell(w)}" for w in report["warnings"]]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
