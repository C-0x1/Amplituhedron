"""Order-preserving parallel maps with deterministic per-task seeds and a serial fallback."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

from amplituhedron.core.errors import ValidationError

__all__ = [
    "default_workers",
    "parallel_map",
]

__features__ = ("R40",)

BACKENDS = ("process", "thread", "serial")


def default_workers() -> int:
    """A sensible number of workers: the number of CPUs available to this process (at least 1).

    Examples
    --------
    >>> default_workers() >= 1
    True
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _apply(task: tuple[Callable[..., Any], Any, int | None]) -> Any:
    fn, item, seed = task
    return fn(item) if seed is None else fn(item, seed)


def parallel_map(
    fn: Callable[..., Any],
    items: Iterable[Any],
    workers: int | None = None,
    seeds: Sequence[int] | None = None,
    chunk_size: int | None = None,
    backend: str = "process",
) -> list[Any]:
    """Apply ``fn`` to every item and return the results in input order.

    When ``seeds`` is given, each task is called as ``fn(item, seed)`` with its own seed.  The
    ``process`` backend needs a picklable, module-level ``fn``.  The serial backend is used when
    ``workers`` is 1 or when the platform cannot fork.  Exceptions raised by a task propagate.

    Examples
    --------
    >>> parallel_map(abs, [-1, 2, -3], backend="serial")
    [1, 2, 3]
    """
    if backend not in BACKENDS:
        raise ValidationError(f"backend must be one of {BACKENDS}, got {backend!r}")
    materialised = list(items)
    if seeds is not None and len(seeds) != len(materialised):
        raise ValidationError("need exactly one seed per item")
    tasks = [(fn, item, None if seeds is None else seeds[i]) for i, item in enumerate(materialised)]
    count = default_workers() if workers is None else int(workers)
    if count < 1:
        raise ValidationError("the number of workers must be at least 1")
    if backend == "serial" or count == 1 or not materialised:
        return [_apply(task) for task in tasks]
    if backend == "process" and not hasattr(os, "fork"):
        return [_apply(task) for task in tasks]
    chunk = 1 if chunk_size is None else max(1, int(chunk_size))
    if backend == "thread":
        with ThreadPoolExecutor(max_workers=count) as pool:
            return list(pool.map(_apply, tasks, chunksize=chunk))
    with ProcessPoolExecutor(max_workers=count) as pool:
        return list(pool.map(_apply, tasks, chunksize=chunk))
