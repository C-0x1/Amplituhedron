"""Active search for a boundary stratum: drive one scaled minor towards zero within the positive cell.

The search works in bridge coordinates of the top cell of ``Gr(k, n)``. Every point of the cell is
a positive matrix ``C(alpha)`` with ``alpha_i > 0``, so the logarithms ``theta_i = log alpha_i`` are
unconstrained, and bounding them keeps the search in a compact region. The objective is the log of
the target scaled minor (the maximal minor divided by the largest one in absolute value), plus a
quadratic penalty whenever another scaled minor falls below ``floor``. The minimisation uses
``scipy.optimize.minimize`` with the L-BFGS-B method, a projected quasi-Newton method that respects
the bounds at every step, and the path of the target minor is recorded at each iterate.

The result is numeric. The boundary distance it reports is the smallest non-zero scaled minor of
the matrix reached, which is the quantity that :mod:`amplituhedron.grassmannian.boundary_detector`
computes exactly for a rational matrix.

Examples
--------
>>> seek_boundary(2, 4, (1, 3), seed=0, steps=50).value["reduction"] > 1
True
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.bridges import bridge_decomposition, bridge_matrix_generic

__all__ = ["seek_boundary"]
__features__ = ("AI59",)

_TINY = 1e-300
_METHOD = "L-BFGS-B on log-bridge coordinates with a quadratic penalty for the minor floor"


def _scaled_minors(C: np.ndarray, n: int, k: int) -> dict[tuple[int, ...], float]:
    minors = {
        I: float(abs(np.linalg.det(C[:, [i - 1 for i in I]])))
        for I in itertools.combinations(range(1, n + 1), k)
    }
    top = max(minors.values())
    return {I: v / top for I, v in minors.items()}


def seek_boundary(
    k: int,
    n: int,
    target_minor: Sequence[int],
    seed: int = 0,
    steps: int = 200,
    *,
    floor: float = 1e-3,
    bound: float = 6.0,
    penalty: float = 10.0,
) -> Result[dict[str, Any]]:
    """Minimise the scaled target minor of a point of the top cell of ``Gr(k, n)``.

    Parameters
    ----------
    k, n
        The Grassmannian, with ``0 < k < n``.
    target_minor
        The ``k`` columns (1-based, increasing) whose maximal minor is driven towards zero.
    seed
        Seed of the random starting point (the logarithmic bridge coordinates are drawn from
        ``[-0.5, 0.5]``).
    steps
        Maximum number of iterations.
    floor
        The other scaled minors are kept at or above this value by the penalty.
    bound
        The logarithmic bridge coordinates are confined to ``[-bound, bound]``.
    penalty
        Weight of the quadratic penalty on the floor.

    Returns
    -------
    Result
        A dictionary with ``target``, ``start_value`` and ``end_value`` (the scaled target minor
        before and after), ``reduction`` (their ratio), ``boundary_distance`` (the smallest
        non-zero scaled minor reached), ``matrix`` and ``alphas`` (the point reached), ``path`` (the
        scaled target minor at every iterate), ``floor_violations``, ``iterations``, ``converged``
        and ``message``.

    Examples
    --------
    >>> result = seek_boundary(2, 5, (1, 3), seed=0, steps=200)
    >>> result.value["reduction"] >= 100
    True
    """
    if not 0 < k < n:
        raise ValidationError(f"need 0 < k < n, got k={k}, n={n}")
    target = tuple(target_minor)
    if len(target) != k or len(set(target)) != k or list(target) != sorted(target):
        raise ValidationError(f"target_minor must be {k} distinct increasing columns, got {target_minor!r}")
    if any(not 1 <= i <= n for i in target):
        raise ValidationError(f"target columns must lie in 1..{n}, got {target_minor!r}")
    if steps < 1 or not 0.0 < floor < 1.0 or bound <= 0.0 or penalty < 0.0:
        raise ValidationError("steps, floor, bound and penalty must be positive (floor below one)")

    cell = AffinePermutation.top_cell(k, n)
    dimension = len(bridge_decomposition(cell).bridges)

    def matrix(theta: np.ndarray) -> np.ndarray:
        alphas = [float(a) for a in np.exp(theta)]
        return np.asarray(bridge_matrix_generic(cell, alphas), dtype=float)

    def objective(theta: np.ndarray) -> float:
        scaled = _scaled_minors(matrix(theta), n, k)
        value = math.log(max(scaled[target], _TINY))
        shortfall = sum(
            max(0.0, math.log(floor) - math.log(max(v, _TINY))) ** 2 for I, v in scaled.items() if target != I
        )
        return value + penalty * shortfall

    rng = make_rng(seed)
    start = rng.uniform(-0.5, 0.5, size=dimension)
    path: list[dict[str, Any]] = []

    def record(theta: np.ndarray) -> None:
        path.append({"step": len(path), "target_value": _scaled_minors(matrix(theta), n, k)[target]})

    record(start)
    outcome = minimize(
        objective,
        start,
        method="L-BFGS-B",
        bounds=[(-bound, bound)] * dimension,
        callback=record,
        options={"maxiter": steps},
    )
    final_theta = np.asarray(outcome.x, dtype=float)
    final_matrix = matrix(final_theta)
    final_scaled = _scaled_minors(final_matrix, n, k)
    start_value = path[0]["target_value"]
    end_value = final_scaled[target]
    nonzero = [v for v in final_scaled.values() if v > 0]
    report: dict[str, Any] = {
        "target": target,
        "start_value": start_value,
        "end_value": end_value,
        "reduction": start_value / end_value if end_value > 0 else math.inf,
        "boundary_distance": min(nonzero),
        "matrix": final_matrix.tolist(),
        "alphas": [float(a) for a in np.exp(final_theta)],
        "path": path,
        "floor_violations": [list(I) for I, v in final_scaled.items() if target != I and v < floor],
        "dimension": dimension,
        "iterations": int(outcome.nit),
        "converged": bool(outcome.success),
        "message": str(outcome.message),
        "seed": seed,
    }
    provenance = Provenance(
        Status.NUMERIC,
        _METHOD,
        assumptions=("the search stays inside the bridge coordinates of the top cell",),
        details={"dimension": dimension, "floor": floor, "bound": bound},
    )
    return Result(report, provenance)
