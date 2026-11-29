"""Stability of positivity under perturbations of the matrix entries."""

from __future__ import annotations

from typing import Any

import numpy as np

from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import make_rng
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import to_exact, to_float
from amplituhedron.grassmannian.minors import maximal_minors

__all__ = ["exact_vs_float", "flip_probability", "minor_gradient_bound", "positivity_margin", "safe_radius"]
__features__ = ("R07",)


def _signed_minors(C: Any) -> dict[Any, Any]:
    minors = maximal_minors(C)
    sign = 1 if sum(1 for v in minors.values() if v > 0) >= sum(1 for v in minors.values() if v < 0) else -1
    return {I: sign * v for I, v in minors.items()}


def positivity_margin(C: Any) -> float:
    """Smallest minor divided by the product of the ``k`` largest column norms.

    The quantity is invariant under rescaling of the matrix and vanishes on the boundary.

    Notes
    -----
    Status: numeric (floating-point norm of exactly computed minors).
    """
    A = to_float(C)
    norms = np.sort(np.linalg.norm(A, axis=0))[::-1][: A.shape[0]]
    return float(min(_signed_minors(C).values())) / float(np.prod(norms))


def minor_gradient_bound(C: Any, I: Any) -> float:
    """Sum of the absolute cofactors of the block ``C_I``.

    A perturbation of size at most ``eps`` in every entry changes the minor by at most
    ``eps`` times this number, to first order.
    """
    A = to_exact(C)
    block = [[row[j - 1] for j in I] for row in A]
    k = len(block)
    if k == 1:
        return 1.0
    total = 0.0
    for r in range(k):
        for c in range(k):
            sub = [[block[a][b] for b in range(k) if b != c] for a in range(k) if a != r]
            total += abs(float(det(sub)))
    return total


def safe_radius(C: Any) -> float:
    """First-order estimate of the entrywise perturbation that keeps all minors positive.

    Notes
    -----
    Status: numeric.  This is an estimate (half the first-order bound), not a certificate.
    """
    minors = _signed_minors(C)
    return min(float(v) / minor_gradient_bound(C, I) / 2 for I, v in minors.items())


def flip_probability(C: Any, sigma: float, trials: int = 200, seed: int | None = None) -> float:
    """Monte-Carlo fraction of Gaussian entrywise perturbations that destroy total positivity."""
    A = to_float(C)
    k, n = A.shape
    idx = np.array([[j - 1 for j in I] for I in k_subsets(n, k)])
    rng = make_rng(seed)
    flips = 0
    for _ in range(trials):
        B = A + rng.normal(0.0, sigma, size=A.shape)
        dets = np.linalg.det(np.transpose(B[:, idx], (1, 0, 2)))
        if not (np.all(dets > 0) or np.all(dets < 0)):
            flips += 1
    return flips / trials


def exact_vs_float(C: Any) -> dict[str, Any]:
    """Compare exact minors with ``float64`` determinants of the rounded matrix."""
    A = to_float(C)
    exact = maximal_minors(C)
    max_abs, max_rel, disagree = 0.0, 0.0, []
    for I, v in exact.items():
        approx = float(np.linalg.det(A[:, [j - 1 for j in I]]))
        err = abs(approx - float(v))
        max_abs = max(max_abs, err)
        if v != 0:
            max_rel = max(max_rel, err / abs(float(v)))
        if (approx > 0) != (v > 0) or (approx < 0) != (v < 0):
            disagree.append(I)
    return {"max_abs_error": max_abs, "max_rel_error": max_rel, "sign_disagreements": disagree}
