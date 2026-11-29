"""Optional acceleration of exact determinants with python-flint.

When python-flint is installed, :func:`det_fast` uses its rational matrices; otherwise it falls
back to the built-in elimination.  Both paths return identical exact results.
"""

from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np

from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import random_fraction_matrix
from amplituhedron.core.types import to_exact

__all__ = ["backend_name", "benchmark_det", "det_fast"]
__features__ = ("R01",)


def _flint() -> Any:
    try:
        import flint
    except ImportError:
        return None
    return flint  # pragma: no cover - only with the optional dependency


def backend_name() -> str:
    """Return ``"flint"`` when python-flint is importable and ``"fractions"`` otherwise."""
    return "flint" if _flint() is not None else "fractions"


def det_fast(M: Any) -> Fraction:
    """Exact determinant using the fastest available backend.

    Examples
    --------
    >>> det_fast([[1, 2], [3, 4]])
    Fraction(-2, 1)
    """
    A = to_exact(M)
    flint = _flint()
    if flint is None:
        return det(A)
    entries = [flint.fmpq(x.numerator, x.denominator) for row in A for x in row]  # pragma: no cover
    value = flint.fmpq_mat(len(A), len(A[0]), entries).det()  # pragma: no cover
    return Fraction(int(value.p), int(value.q))  # pragma: no cover


def benchmark_det(size: int, repeats: int = 3, seed: int = 0) -> dict[str, Any]:
    """Time the available determinant backends on a random integer matrix."""
    M = random_fraction_matrix(np.random.default_rng(seed), size, size)

    def best(fn: Any) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn(M)
            times.append(time.perf_counter() - start)
        return min(times)

    out: dict[str, Any] = {"size": size, "backend": backend_name(), "fractions_seconds": best(det)}
    if _flint() is not None:
        out["flint_seconds"] = best(det_fast)  # pragma: no cover
    return out
