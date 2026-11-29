"""Dimension and degeneracy diagnostics for point configurations and images."""

from __future__ import annotations

from typing import Any

import numpy as np

from amplituhedron.core.exact_linalg import matmul, rank
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.tree.brackets import all_brackets

__all__ = ["affine_dimension", "degeneracy_report", "is_generic", "point_cloud_rank", "projective_dimension"]
__features__ = ("R18",)


def affine_dimension(points: Any) -> int:
    """Dimension of the affine span of the points (exact).

    Examples
    --------
    >>> affine_dimension([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
    2
    """
    P = to_exact(points)
    if len(P) == 1:
        return 0
    return rank([[a - b for a, b in zip(row, P[0])] for row in P[1:]])


def projective_dimension(points: Any) -> int:
    """Dimension of the projective span of the points given in homogeneous coordinates (exact)."""
    return rank(points) - 1


def point_cloud_rank(points_float: Any, tol: float | None = None, center: bool = False) -> dict[str, Any]:
    """Numerical rank of a point cloud from its singular values.

    Returns the rank, the tolerance used, the singular values and the ratio between the smallest
    retained and the largest discarded singular value (``inf`` when nothing is discarded).  A
    small gap means the rank is not reliable.
    """
    A = np.asarray(points_float, dtype=float)
    A = A.reshape(len(A), -1)
    if center:
        A = A - A.mean(axis=0)
    s = np.linalg.svd(A, compute_uv=False)
    top = float(s[0]) if len(s) else 0.0
    used = float(tol) if tol is not None else max(A.shape) * np.finfo(float).eps * top
    r = int((s > used).sum())
    discarded = float(s[r]) if r < len(s) else 0.0
    gap = float("inf") if r == 0 or discarded == 0.0 else float(s[r - 1]) / discarded
    return {"rank": r, "tol": used, "singular_values": [float(x) for x in s], "gap": gap}


def degeneracy_report(C: Any, Z: Any) -> Result[dict[str, Any]]:
    """Exact ranks of ``C`` and ``Y = C Z`` with the vanishing minors of ``C`` and vanishing brackets."""
    A, B = to_exact(C), to_exact(Z)
    Y = matmul(A, B)
    report = {
        "rank_C": rank(A),
        "rank_Y": rank(Y),
        "k": len(A),
        "vanishing_minors": [I for I, v in maximal_minors(A).items() if v == 0],
        "vanishing_brackets": [I for I, v in all_brackets(Y, B).items() if v == 0],
    }
    return Result(report, Provenance(Status.EXACT, "exact ranks, minors and brackets"))


def is_generic(C: Any, Z: Any) -> bool:
    """Return ``True`` when ``C`` and ``Y`` have full rank and no minor of ``C`` or bracket vanishes."""
    r = degeneracy_report(C, Z).value
    full = r["rank_C"] == r["k"] == r["rank_Y"]
    return full and not r["vanishing_minors"] and not r["vanishing_brackets"]
