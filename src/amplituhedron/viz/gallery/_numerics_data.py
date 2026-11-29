"""Private data for the numerics figures: Hilbert matrices, timings, a seeded sweep and certificates.

Timings are measured when a figure is rendered, so they differ between machines and between runs.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb, lcm
from time import perf_counter
from typing import Any

import mpmath
import numpy as np

from amplituhedron.core.exact_linalg import det
from amplituhedron.core.types import ExactMatrix
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.sampling import sample_many, sample_positive
from amplituhedron.hpc.batched import minors_batch
from amplituhedron.hpc.parallel import default_workers, parallel_map
from amplituhedron.hpc.profiling import fit_exponent, scaling_study
from amplituhedron.numerical.certify import certify_with_intervals
from amplituhedron.numerical.conditioning import condition_number_mp
from amplituhedron.numerical.crossval import cross_validate
from amplituhedron.numerical.precision import det_mp
from amplituhedron.numerical.precision_sweep import error_versus_digits

__all__: list[str] = []

DIGITS = (10, 15, 20, 25, 30, 40, 50, 60)
TOLERANCE = 1e-9  # the relative tolerance of cross-validation for float methods
EPSILON = float(np.finfo(float).eps)


def hilbert(n: int) -> ExactMatrix:
    """The ``n x n`` Hilbert matrix with exact rational entries."""
    return [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]


def integer_hilbert(n: int) -> list[list[int]]:
    """The Hilbert matrix multiplied by the least common multiple of its denominators."""
    scale = lcm(*range(1, 2 * n))
    return [[int(scale * entry) for entry in row] for row in hilbert(n)]


def _mp(value: Any) -> Any:
    """An exact or floating value as an mpmath number at the current working precision."""
    if isinstance(value, Fraction):
        return mpmath.mpf(value.numerator) / mpmath.mpf(value.denominator)
    return mpmath.mpf(value)


def precision_rows(sizes: tuple[int, ...] = (6, 8, 10, 12)) -> dict[int, list[dict[str, Any]]]:
    """Relative error of the determinant of each Hilbert matrix at each working precision."""
    rows = {}
    for n in sizes:
        matrix = hilbert(n)

        def exact(matrix: ExactMatrix = matrix) -> Fraction:
            return det(matrix)

        def approximate(digits: int, matrix: ExactMatrix = matrix) -> Any:
            return det_mp(matrix, digits)

        rows[n] = error_versus_digits(exact, approximate, DIGITS)
    return rows


def condition_numbers(sizes: tuple[int, ...] = tuple(range(2, 15))) -> dict[int, float]:
    """The condition number of each Hilbert matrix, computed with 50 digits from exact entries."""
    return {n: condition_number_mp(hilbert(n), 50) for n in sizes}


def minors_scaling(sizes: tuple[int, ...] = (8, 10, 12, 14, 16, 20, 24)) -> dict[str, Any]:
    """Wall time of 100 batched ``3 x n`` minors computations, with the fitted exponents."""
    rng = np.random.default_rng(0)
    study = scaling_study(lambda n: minors_batch(rng.random((100, 3, n))), list(sizes), repeats=5)
    seconds = [row["seconds"] for row in study]
    counts = [comb(n, 3) for n in sizes]
    return {
        "sizes": list(sizes),
        "seconds": seconds,
        "counts": counts,
        "exponent": fit_exponent(sizes, seconds),
        "count_exponent": fit_exponent(sizes, counts),
    }


def determinant_methods(sizes: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10)) -> dict[int, dict[str, Any]]:
    """Cross-validation of the determinant methods on integer Hilbert matrices.

    For each size: whether all methods agree, the deviation of each method from the exact determinant
    and the time each method took.
    """
    out = {}
    for n in sizes:
        matrix = integer_hilbert(n)
        report = cross_validate("det", matrix).value
        exact = det(matrix)
        with mpmath.workdps(80):
            reference = _mp(exact)
            deviation = {
                name: float(abs((_mp(value) - reference) / reference))
                for name, value in report["values"].items()
            }
        out[n] = {
            "agree": report["agree"],
            "disagreements": report["disagreements"],
            "deviation": deviation,
            "seconds": dict(report["timings_seconds"]),
        }
    return out


def seeded_task(size: int, seed: int) -> str:
    """The sum of all maximal minors of ``size`` sampled positive matrices, as an exact fraction."""
    total = Fraction(0)
    for sample in sample_many(3, 8, size, "cauchy", seed):
        total += sum(maximal_minors(sample.matrix).values(), Fraction(0))
    return str(total)


def parallel_sweep(task_counts: tuple[int, ...] = (4, 8, 16, 32), size: int = 12) -> dict[str, Any]:
    """Serial and process-based wall times of a seeded sweep, and whether the results are identical."""
    workers = max(2, min(4, default_workers()))
    rows = []
    for count in task_counts:
        seeds = list(range(100, 100 + count))
        started = perf_counter()
        serial = parallel_map(seeded_task, [size] * count, seeds=seeds, backend="serial")
        middle = perf_counter()
        forked = parallel_map(seeded_task, [size] * count, workers=workers, seeds=seeds, backend="process")
        ended = perf_counter()
        rows.append(
            {
                "tasks": count,
                "serial": middle - started,
                "parallel": ended - middle,
                "equal": serial == forked,
            }
        )
    return {"workers": workers, "available": default_workers(), "rows": rows}


def certification_outcomes(count: int = 40) -> dict[str, Any]:
    """How many of ``count`` sampled positive matrices are certified positive at each entry uncertainty."""
    errors = [10.0**e for e in (-10, -9, -8, -7, -6, -5, -4, -3, -2, -1)]
    samples = [sample.matrix for sample in sample_many(3, 6, count, "cauchy", 5)]
    certified = []
    statuses: set[str] = set()
    for rel_err in errors:
        results = [certify_with_intervals(matrix, rel_err) for matrix in samples]
        certified.append(sum(result.value == "CERTIFIED" for result in results))
        statuses.update(result.status.value for result in results)
    exact_positive = sum(all(value > 0 for value in maximal_minors(matrix).values()) for matrix in samples)
    return {
        "errors": errors,
        "certified": certified,
        "count": count,
        "statuses": sorted(statuses),
        "exact_positive": exact_positive,
        "example": sample_positive(3, 6, "cauchy", seed=5).matrix,
    }
