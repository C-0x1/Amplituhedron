"""Totally positive matrices: brute-force and efficient tests, and Cauchy constructions."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations, pairwise
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import make_rng, random_positive_fraction
from amplituhedron.core.types import ExactMatrix, Subset, to_exact, to_fraction

__all__ = [
    "all_minors",
    "cauchy_matrix",
    "initial_minors",
    "is_totally_positive_matrix",
    "random_tp_matrix",
    "tp_by_initial_minors",
]
__features__ = ("R04",)


def all_minors(A: Any) -> dict[tuple[Subset, Subset], Fraction]:
    """Every square minor, keyed by 1-based ``(rows, cols)``."""
    M = to_exact(A)
    out = {}
    for size in range(1, min(len(M), len(M[0])) + 1):
        for rows in combinations(range(1, len(M) + 1), size):
            for cols in combinations(range(1, len(M[0]) + 1), size):
                out[(rows, cols)] = det([[M[r - 1][c - 1] for c in cols] for r in rows])
    return out


def is_totally_positive_matrix(A: Any) -> bool:
    """Brute force: every minor is positive."""
    return all(v > 0 for v in all_minors(A).values())


def initial_minors(A: Any) -> dict[tuple[int, int], Fraction]:
    """For each entry ``(i, j)``: the contiguous minor ending there of maximal size ``min(i, j)``."""
    M = to_exact(A)
    out = {}
    for i in range(1, len(M) + 1):
        for j in range(1, len(M[0]) + 1):
            s = min(i, j)
            out[(i, j)] = det([[M[r][c] for c in range(j - s, j)] for r in range(i - s, i)])
    return out


def tp_by_initial_minors(A: Any) -> bool:
    """Gasca-Pena criterion: total positivity is equivalent to positivity of the initial minors.

    Notes
    -----
    Status: theorem.  Uses ``k * m`` determinants instead of all minors.

    References
    ----------
    [GascaPena1992]
    """
    return all(v > 0 for v in initial_minors(A).values())


def cauchy_matrix(xs: Sequence[Any], ys: Sequence[Any]) -> ExactMatrix:
    """The Cauchy matrix ``1 / (x_i + y_j)``, totally positive for positive increasing nodes."""
    x, y = [to_fraction(v) for v in xs], [to_fraction(v) for v in ys]
    for nodes in (x, y):
        if any(v <= 0 for v in nodes) or any(a >= b for a, b in pairwise(nodes)):
            raise ValidationError("Cauchy nodes must be positive and strictly increasing")
    return [[1 / (a + b) for b in y] for a in x]


def random_tp_matrix(k: int, m: int, rng: np.random.Generator | None = None) -> ExactMatrix:
    """A random totally positive ``k x m`` Cauchy matrix with rational nodes."""
    generator = rng if rng is not None else make_rng()

    def nodes(count: int) -> list[Fraction]:
        out, total = [], Fraction(0)
        for _ in range(count):
            total += random_positive_fraction(generator)
            out.append(total)
        return out

    return cauchy_matrix(nodes(k), nodes(m))
