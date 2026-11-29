"""Detection of numerical rank deficiency and near-vanishing minors in floating-point data."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import Subset, shape, to_float
from amplituhedron.numerical.conditioning import DEFAULT_THRESHOLD, worst_conditioned_minor

__all__ = [
    "degeneracy_report",
    "is_degenerate",
    "near_zero_minors_float",
    "numerical_rank",
    "rank_deficiency",
]

DEFAULT_MINOR_TOL = 1e-12


def _float_minors(C: Any) -> dict[Subset, float]:
    A = to_float(C)
    k, n = A.shape
    if k > n or k == 0:
        raise ValidationError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    return {subset: float(np.linalg.det(A[:, [c - 1 for c in subset]])) for subset in k_subsets(n, k)}


def near_zero_minors_float(C: Any, tol: float | None = None) -> list[tuple[Subset, float]]:
    """Maximal minors whose floating-point size, relative to the largest minor, is at most ``tol``.

    Examples
    --------
    >>> [subset for subset, _ in near_zero_minors_float([[1, 0, 1], [1, 1e-14, 2]])]
    [(1, 2), (2, 3)]
    """
    threshold = DEFAULT_MINOR_TOL if tol is None else tol
    minors = _float_minors(C)
    scale = max(abs(v) for v in minors.values())
    if scale == 0:
        return [(subset, 0.0) for subset in minors]
    flagged = [(subset, abs(v) / scale) for subset, v in minors.items() if abs(v) / scale <= threshold]
    return flagged


def numerical_rank(M: Any, tol: float | None = None) -> dict[str, Any]:
    """Numerical rank from the singular values, with the gap between the last kept and first dropped one.

    The tolerance defaults to the usual ``max(m, n) * eps * sigma_max``.  The gap is the ratio
    ``sigma_r / sigma_{r+1}`` (``inf`` when the dropped singular value is exactly zero).

    Examples
    --------
    >>> numerical_rank([[1, 2], [2, 4]])["rank"]
    1
    """
    A = to_float(M)
    if A.size == 0:
        raise ValidationError("the numerical rank of an empty matrix is undefined")
    s = np.linalg.svd(A, compute_uv=False)
    cutoff = tol if tol is not None else max(A.shape) * float(np.finfo(float).eps) * float(s[0])
    r = int(np.sum(s > cutoff))
    gap: float | None = None
    if 0 < r < len(s):
        gap = math.inf if s[r] == 0 else float(s[r - 1] / s[r])
    return {"rank": r, "singular_values": [float(v) for v in s], "gap": gap, "tolerance": float(cutoff)}


def rank_deficiency(M: Any) -> int:
    """How far the numerical rank falls short of the full rank ``min(rows, columns)``.

    Examples
    --------
    >>> rank_deficiency([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    1
    """
    k, n = shape(M)
    return min(k, n) - int(numerical_rank(M)["rank"])


def degeneracy_report(C: Any) -> Result[dict[str, Any]]:
    """Diagnose a floating-point ``k x n`` matrix and recommend how to proceed (numeric status).

    The recommendation is ``"use exact mode"`` when a maximal minor is numerically zero, ``"increase
    precision"`` when a square block is ill-conditioned, and ``"ok"`` otherwise.

    Examples
    --------
    >>> degeneracy_report([[1, 0, 1], [1, 1e-14, 2]]).value["recommendation"]
    'use exact mode'
    """
    k, n = shape(C)
    rank_info = numerical_rank(C)
    near_zero = near_zero_minors_float(C)
    subset, condition = worst_conditioned_minor(C)
    ill_conditioned = condition > DEFAULT_THRESHOLD
    if near_zero:
        recommendation = "use exact mode"
    elif ill_conditioned:
        recommendation = "increase precision"
    else:
        recommendation = "ok"
    report = {
        "shape": (k, n),
        "numerical_rank": rank_info["rank"],
        "expected_rank": k,
        "near_zero_minors": near_zero,
        "worst_minor": subset,
        "condition": condition,
        "ill_conditioned": ill_conditioned,
        "recommendation": recommendation,
    }
    return Result(report, Provenance(Status.NUMERIC, "SVD ranks, relative minors and condition numbers"))


def is_degenerate(C: Any) -> bool:
    """Whether a floating-point ``k x n`` matrix has a numerically vanishing minor or lost rank.

    Examples
    --------
    >>> is_degenerate([[1, 0], [0, 1]])
    False
    """
    k, n = shape(C)
    return bool(near_zero_minors_float(C)) or int(numerical_rank(C)["rank"]) < min(k, n)
