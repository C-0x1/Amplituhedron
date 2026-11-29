r"""Dual coordinates, planar invariants and dual-conformal cross-ratios.

With :math:`x_{i+1} = x_i - p_i` the squared distances are

.. math::

   x_{ij}^2 = (p_i + \dots + p_{j-1})^2
            = \frac{\langle i{-}1\; i\; j{-}1\; j \rangle}
                   {\langle i{-}1\, i \rangle \langle j{-}1\, j \rangle} .
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.exact_linalg import matmul
from amplituhedron.core.rng import make_rng
from amplituhedron.core.types import to_exact
from amplituhedron.physics.kinematics import Kinematics
from amplituhedron.physics.momentum_twistors import four_bracket
from amplituhedron.physics.spinors import angle

__all__ = [
    "cross_ratio",
    "hexagon_cross_ratios",
    "is_dual_conformal_invariant",
    "planar_invariant",
    "x_squared",
]


def x_squared(Z: Any, i: int, j: int) -> Fraction:
    r"""The squared distance :math:`x_{ij}^2` from momentum twistors (cyclic 1-based labels)."""
    rows = to_exact(Z)
    n = len(rows)
    lam = [row[:2] for row in rows]
    a, b = (i - 2) % n + 1, (i - 1) % n + 1
    c, d = (j - 2) % n + 1, (j - 1) % n + 1
    den = angle(lam, a, b) * angle(lam, c, d)
    if den == 0:
        raise DegeneracyError("an adjacent angle bracket vanishes")
    return four_bracket(rows, a, b, c, d) / den


def planar_invariant(kin: Kinematics, i: int, j: int) -> Fraction:
    r"""The invariant :math:`(p_i + \dots + p_{j-1})^2` with cyclic labels (equal to :math:`x_{ij}^2`)."""
    n = kin.n
    count = (j - i) % n
    return kin.mandelstam(*[(i + t - 1) % n + 1 for t in range(count)])


def cross_ratio(Z: Any, i: int, j: int, k: int, l: int) -> Fraction:
    r"""The cross-ratio :math:`x_{ij}^2 x_{kl}^2 / (x_{ik}^2 x_{jl}^2)`."""
    den = x_squared(Z, i, k) * x_squared(Z, j, l)
    if den == 0:
        raise DegeneracyError("a distance in the denominator vanishes")
    return x_squared(Z, i, j) * x_squared(Z, k, l) / den


def hexagon_cross_ratios(Z: Any) -> tuple[Fraction, Fraction, Fraction]:
    r"""The three cross-ratios of six particles.

    :math:`u = x_{13}^2 x_{46}^2 / (x_{14}^2 x_{36}^2)` and its two cyclic images.
    """

    def shifted(s: int) -> Fraction:
        a, b, c, d = (1 + s, 3 + s, 4 + s, 6 + s)
        return cross_ratio(Z, a, b, c, d)

    return shifted(0), shifted(1), shifted(2)


def is_dual_conformal_invariant(fn: Callable[[Any], Any], Z: Any, seed: int | None = None) -> bool:
    """Test invariance of ``fn(Z)`` under a random ``SL(4)`` map and positive rescalings of the rows."""
    rows = to_exact(Z)
    rng = make_rng(seed)

    def unit_triangular(lower: bool) -> list[list[Fraction]]:
        def entry(i: int, j: int) -> Fraction:
            if i == j:
                return Fraction(1)
            return Fraction(int(rng.integers(-3, 4))) if (i > j) == lower else Fraction(0)

        return [[entry(i, j) for j in range(4)] for i in range(4)]

    moved = matmul(rows, matmul(unit_triangular(True), unit_triangular(False)))
    factors = [Fraction(int(rng.integers(1, 6)), int(rng.integers(1, 6))) for _ in moved]
    scaled = [[t * x for x in row] for t, row in zip(factors, moved)]
    reference = fn(rows)
    return bool(fn(moved) == reference and fn(scaled) == reference)
