r"""Sensitivity of brackets and of the map :math:`Y = C Z` to perturbations of the external data."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import Any

import numpy as np

from amplituhedron.core.errors import PositivityError, ValidationError
from amplituhedron.core.exact_linalg import det, matmul
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import ExactMatrix, to_exact, to_float, to_fraction
from amplituhedron.core.validation import check_labels
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.external_data import is_positive_data
from amplituhedron.tree.facets import facet_labels
from amplituhedron.tree.membership import in_interior

__all__ = ["bracket_gradient", "condition_number_of_map", "perturb_data", "sensitivity_report"]
__features__ = ("R21",)


def bracket_gradient(Y: Any, Z: Any, labels: Iterable[int], C: Any = None) -> ExactMatrix:
    r"""Exact derivative of :math:`\langle Y\, a_1 \dots a_m \rangle` with respect to every entry of ``Z``.

    With ``C = None`` the matrix ``Y`` is held fixed and only the rows :math:`Z_{a_j}` contribute
    (their cofactors).  With ``C`` given, ``Y = C Z`` moves with the data and the cofactors of the
    rows of ``Y`` are added through the chain rule.
    """
    A, B = to_exact(Y), to_exact(Z)
    n, d, k = len(B), len(B[0]), len(A)
    labs = check_labels(labels, n)
    if len(set(labs)) != len(labs) or k + len(labs) != d:
        raise ValidationError("labels must be distinct and complete the rows of Y to a square matrix")
    M = A + [B[a - 1] for a in labs]

    def cofactor(r: int, c: int) -> Fraction:
        minor = [[x for cc, x in enumerate(row) if cc != c] for rr, row in enumerate(M) if rr != r]
        return (-1) ** (r + c) * (det(minor) if minor else Fraction(1))

    cof = [[cofactor(r, c) for c in range(d)] for r in range(d)]
    grad = [[Fraction(0)] * d for _ in range(n)]
    for j, a in enumerate(labs):
        grad[a - 1] = [g + x for g, x in zip(grad[a - 1], cof[k + j])]
    if C is not None:
        weights = to_exact(C)
        for r in range(k):
            for i in range(n):
                if weights[r][i] != 0:
                    grad[i] = [g + weights[r][i] * x for g, x in zip(grad[i], cof[r])]
    return grad


def condition_number_of_map(C: Any, Z: Any) -> float:
    r"""The number :math:`\|C\|_2 \|Z\|_2 / \sigma_k(C Z)` (numeric).

    It bounds, to first order, the rotation of the plane spanned by the rows of :math:`Y = C Z`
    caused by relative perturbations of size one in :math:`C` and :math:`Z`; it is infinite when
    :math:`Y` loses rank.
    """
    A, B = to_float(C), to_float(Z)
    smallest = float(np.linalg.svd(A @ B, compute_uv=False)[-1])
    if smallest == 0.0:
        return float("inf")
    return float(np.linalg.norm(A, 2) * np.linalg.norm(B, 2) / smallest)


def _direction(B: ExactMatrix, seed: int | None) -> ExactMatrix:
    rng = make_rng(seed)
    scale = [max(abs(row[j]) for row in B) for j in range(len(B[0]))]
    return [[Fraction(int(rng.integers(-1000, 1001)), 1000) * scale[j] for j in range(len(row))] for row in B]


def perturb_data(Z: Any, eps: Any, seed: int | None = None) -> ExactMatrix:
    """Exact perturbation ``Z + eps * D`` with a seeded direction ``D`` scaled column by column.

    Each entry of ``D`` is a random rational in ``[-1, 1]`` times the largest absolute entry of its
    column, so the direction does not depend on ``eps``.

    Raises
    ------
    PositivityError
        If the perturbed matrix is no longer positive.
    """
    B = to_exact(Z)
    e = to_fraction(eps)
    D = _direction(B, seed)
    out = [[x + e * dx for x, dx in zip(row, drow)] for row, drow in zip(B, D)]
    if not is_positive_data(out):
        raise PositivityError(f"the perturbation of size {e} destroys the positivity of Z")
    return out


def sensitivity_report(C: Any, Z: Any, m: int, eps: Any, seed: int = 0) -> Result[dict[str, Any]]:
    """Compare first-order predictions of the facet brackets with exact recomputation.

    For every facet bracket of ``Y = C Z`` the report lists its value, the first-order prediction
    after the perturbation :func:`perturb_data`, the exact new value and their difference, which
    is of second order in ``eps``.  It also records whether the point stays inside.
    """
    A, B = to_exact(C), to_exact(Z)
    e = to_fraction(eps)
    B2 = perturb_data(B, e, seed)
    D = _direction(B, seed)
    Y, Y2 = matmul(A, B), matmul(A, B2)
    labels = facet_labels(len(B), len(A), m) if m != 1 else [(i,) for i in range(1, len(B) + 1)]
    rows: dict[tuple[int, ...], dict[str, Fraction]] = {}
    for labs in labels:
        value = bracket(Y, B, labs)
        grad = bracket_gradient(Y, B, labs, A)
        slope = sum((g * dx for grow, drow in zip(grad, D) for g, dx in zip(grow, drow)), Fraction(0))
        exact = bracket(Y2, B2, labs)
        rows[labs] = {"value": value, "predicted": value + e * slope, "exact": exact}
        rows[labs]["error"] = exact - rows[labs]["predicted"]
    report = {
        "eps": e,
        "brackets": rows,
        "max_abs_error": max(abs(r["error"]) for r in rows.values()),
        "max_rel_error": max(abs(r["error"] / r["exact"]) for r in rows.values() if r["exact"] != 0),
        "inside_before": in_interior(Y, B, m),
        "inside_after": in_interior(Y2, B2, m),
    }
    return Result(report, Provenance(Status.EXACT, "cofactor gradients against exact recomputation"))
