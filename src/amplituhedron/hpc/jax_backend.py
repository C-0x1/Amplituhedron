"""Optional JAX implementation of batched minors, with an honest benchmark and backend choice."""

from __future__ import annotations

from itertools import combinations
from time import perf_counter
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError, require
from amplituhedron.core.types import to_float

__all__ = [
    "benchmark_backends",
    "jax_available",
    "minors_jax",
    "select_backend",
]

SPEED_THRESHOLD = 1.5


def jax_available() -> bool:
    """Whether JAX can be imported in this environment.

    Examples
    --------
    >>> isinstance(jax_available(), bool)
    True
    """
    try:
        import jax  # noqa: F401
    except ImportError:
        return False
    return True


def _require_jax() -> Any:
    return require("jax", "accel")


def minors_jax(C: Any) -> np.ndarray:
    """All maximal minors of a ``k x n`` matrix computed with a compiled, vectorised JAX kernel.

    JAX works in 32-bit floats unless ``jax_enable_x64`` is set, which is the caller's decision.

    Raises
    ------
    OptionalDependencyError
        If JAX is not installed; install it with ``pip install 'amplituhedron[accel]'``.
    """
    jax = _require_jax()
    import jax.numpy as jnp

    A = to_float(C)
    k, n = A.shape
    if k > n or k == 0:
        raise ValidationError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    selections = jnp.asarray(np.array(list(combinations(range(n), k)), dtype=np.int32))
    values = jnp.asarray(A)

    def minor(cols: Any) -> Any:
        return jnp.linalg.det(values[:, cols])

    kernel = jax.jit(jax.vmap(minor))
    return np.asarray(kernel(selections))


def _time_numpy(batch: np.ndarray, repeats: int) -> float:
    from amplituhedron.hpc.batched import minors_batch

    best = float("inf")
    for _ in range(repeats):
        started = perf_counter()
        minors_batch(batch)
        best = min(best, perf_counter() - started)
    return best


def benchmark_backends(k: int, n: int, batch: int, repeats: int = 3) -> dict[str, Any]:
    """Time NumPy and JAX on a random batch and recommend JAX only when it is clearly faster.

    The JAX timing includes the first call, which compiles the kernel, and a separate steady-state
    timing.  Without JAX the report still contains the NumPy timing and ``recommended == "numpy"``.

    Examples
    --------
    >>> report = benchmark_backends(2, 4, 8, repeats=1)
    >>> report["recommended"] in {"numpy", "jax"} and "numpy" in report["timings"]
    True
    """
    if not (1 <= k <= n) or batch < 1:
        raise ValidationError("need 1 <= k <= n and a positive batch size")
    rng = np.random.default_rng(0)
    sample = rng.standard_normal((batch, k, n))
    timings: dict[str, float] = {"numpy": _time_numpy(sample, repeats)}
    report: dict[str, Any] = {"k": k, "n": n, "batch": batch, "jax_available": jax_available()}
    if report["jax_available"]:
        jax_kernel_first = perf_counter()
        for matrix in sample:
            minors_jax(matrix)
        timings["jax_including_compilation"] = perf_counter() - jax_kernel_first
        steady = float("inf")
        for _ in range(repeats):
            started = perf_counter()
            for matrix in sample:
                minors_jax(matrix)
            steady = min(steady, perf_counter() - started)
        timings["jax"] = steady
        recommended = "jax" if steady * SPEED_THRESHOLD <= timings["numpy"] else "numpy"
    else:
        recommended = "numpy"
    report["timings"] = timings
    report["recommended"] = recommended
    return report


def select_backend(k: int, n: int, batch: int) -> str:
    """``"jax"`` or ``"numpy"`` for a batch of this shape, from a short benchmark.

    Examples
    --------
    >>> select_backend(2, 4, 8) in {"numpy", "jax"}
    True
    """
    if not jax_available():
        return "numpy"
    return str(benchmark_backends(k, n, batch, repeats=2)["recommended"])
