"""Wall time, peak memory and empirical scaling exponents of numerical kernels."""

from __future__ import annotations

import sys
import tracemalloc
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError

__all__ = [
    "ProfileRecord",
    "fit_exponent",
    "memory_of",
    "profile",
    "profile_report",
    "scaling_study",
]

__features__ = ("R41",)


@dataclass
class ProfileRecord:
    """Measurements of one profiled block: wall time in seconds and peak traced memory in bytes."""

    wall_seconds: float = 0.0
    peak_bytes: int = 0


@contextmanager
def profile() -> Iterator[ProfileRecord]:
    """Measure the enclosed block; the record is filled when the block exits.

    Examples
    --------
    >>> with profile() as record:
    ...     _ = sum(range(1000))
    >>> record.wall_seconds >= 0
    True
    """
    record = ProfileRecord()
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    started = perf_counter()
    try:
        yield record
    finally:
        record.wall_seconds = perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        record.peak_bytes = int(peak)
        if not already_tracing:
            tracemalloc.stop()


def scaling_study(fn: Callable[[int], Any], sizes: Sequence[int], repeats: int = 3) -> list[dict[str, Any]]:
    """Best-of-``repeats`` wall time and peak memory of ``fn(size)`` for each size.

    Examples
    --------
    >>> rows = scaling_study(lambda n: sum(range(n)), [100, 200], repeats=1)
    >>> [row["size"] for row in rows]
    [100, 200]
    """
    if repeats < 1:
        raise ValidationError("need at least one repeat")
    rows: list[dict[str, Any]] = []
    for size in sizes:
        best: ProfileRecord | None = None
        for _ in range(repeats):
            with profile() as record:
                fn(size)
            if best is None or record.wall_seconds < best.wall_seconds:
                best = record
        assert best is not None
        rows.append({"size": int(size), "seconds": best.wall_seconds, "peak_bytes": best.peak_bytes})
    return rows


def fit_exponent(sizes: Sequence[float], times: Sequence[float]) -> float:
    """Least-squares slope of ``log(time)`` against ``log(size)``: the empirical scaling exponent.

    Examples
    --------
    >>> round(fit_exponent([10, 20, 40, 80], [100, 400, 1600, 6400]), 6)
    2.0
    """
    x = np.log(np.asarray(sizes, dtype=float))
    y = np.log(np.asarray(times, dtype=float))
    if x.size < 2 or np.ptp(x) == 0:
        raise ValidationError("need at least two distinct sizes to fit an exponent")
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def profile_report(rows: Sequence[dict[str, Any]]) -> str:
    """A plain-text table of scaling rows with time and peak memory in readable units.

    Examples
    --------
    >>> print(profile_report([{"size": 10, "seconds": 0.5, "peak_bytes": 2048}]).splitlines()[0])
    size      seconds   peak memory
    """
    lines = ["size      seconds   peak memory"]
    for row in rows:
        kib = row["peak_bytes"] / 1024
        lines.append(f"{row['size']:<9} {row['seconds']:<9.4g} {kib:,.1f} KiB")
    return "\n".join(lines)


def memory_of(obj: Any) -> int:
    """Bytes held by an object: exact for numpy arrays and scipy sparse matrices, ``sys.getsizeof`` otherwise.

    Examples
    --------
    >>> memory_of(np.zeros(4))
    32
    """
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    parts = [getattr(obj, name) for name in ("data", "indices", "indptr") if hasattr(obj, name)]
    if parts and all(isinstance(p, np.ndarray) for p in parts):
        return int(sum(p.nbytes for p in parts))
    return int(sys.getsizeof(obj))
