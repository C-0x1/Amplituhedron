r"""Momentum twistors :math:`Z_i = (\lambda_i^1, \lambda_i^2, \mu_i^1, \mu_i^2)`.

Dual points are defined by :math:`x_1 = 0`, :math:`x_{i+1} = x_i - p_i`, and the incidence
relation used here is :math:`\mu_i^{b} = x_i^{2b} \lambda_i^1 - x_i^{1b} \lambda_i^2`; with this
sign Hodges' formula returns the original :math:`\tilde\lambda_i`.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.rng import make_rng
from amplituhedron.core.types import ExactMatrix, to_exact
from amplituhedron.physics.kinematics import Kinematics, hodges_lambda_tilde
from amplituhedron.physics.spinors import add, angle, scale
from amplituhedron.tree.external_data import moment_curve_data

__all__ = [
    "four_bracket",
    "kinematics_from_twistors",
    "lamt_from_twistors",
    "positive_twistors",
    "random_twistors",
    "square_from_brackets",
    "twistors_from_kinematics",
]
__features__ = ("R29",)


def lamt_from_twistors(Z: Any) -> list[list[Fraction]]:
    """The spinors ``lamt_i`` of momentum twistors (Hodges' formula)."""
    return hodges_lambda_tilde(Z)


def kinematics_from_twistors(Z: Any) -> Kinematics:
    """Momentum-conserving kinematics defined by momentum twistors.

    References
    ----------
    [Hodges2013]
    """
    rows = to_exact(Z)
    return Kinematics(
        tuple((r[0], r[1]) for r in rows), tuple((t[0], t[1]) for t in hodges_lambda_tilde(rows))
    )


def twistors_from_kinematics(kin: Kinematics) -> ExactMatrix:
    """Momentum twistors of momentum-conserving kinematics (with ``x_1 = 0``)."""
    if not kin.conserves_momentum():
        raise ValidationError("momentum twistors need momentum-conserving kinematics")
    x = [[Fraction(0)] * 2 for _ in range(2)]
    rows = []
    for i in range(1, kin.n + 1):
        l1, l2 = kin.lam[i - 1]
        rows.append([l1, l2, x[1][0] * l1 - x[0][0] * l2, x[1][1] * l1 - x[0][1] * l2])
        x = add(x, scale(-1, kin.momentum(i)))
    return rows


def four_bracket(Z: Any, i: int, j: int, k: int, l: int) -> Fraction:
    """The determinant ``<i j k l>`` of four momentum twistors (1-based labels)."""
    rows = to_exact(Z)
    return det([rows[a - 1] for a in (i, j, k, l)])


def random_twistors(n: int, seed: int | None = None) -> ExactMatrix:
    """Reproducible random rational twistors with non-vanishing angle brackets."""
    rng = make_rng(seed)
    while True:
        Z = [
            [Fraction(int(rng.integers(-9, 10)), int(rng.integers(1, 4))) for _ in range(4)] for _ in range(n)
        ]
        lam = [row[:2] for row in Z]
        if all(angle(lam, i, j) != 0 for i in range(1, n + 1) for j in range(i + 1, n + 1)):
            return Z


def positive_twistors(n: int) -> ExactMatrix:
    """Twistors on the moment curve at ``t = 1, ..., n``; all ordered four-brackets are positive."""
    return moment_curve_data(range(1, n + 1), 4)


def square_from_brackets(Z: Any, i: int) -> Fraction:
    r"""The bracket ``[i i+1]`` from four-brackets.

    .. math::

       [i\; i{+}1] = \frac{\langle i{-}1\; i\; i{+}1\; i{+}2 \rangle}
           {\langle i{-}1\, i \rangle \langle i\, i{+}1 \rangle \langle i{+}1\, i{+}2 \rangle}
    """
    rows = to_exact(Z)
    n = len(rows)
    lam = [row[:2] for row in rows]
    a, b, c, d = ((i + t - 2) % n + 1 for t in range(4))
    den = angle(lam, a, b) * angle(lam, b, c) * angle(lam, c, d)
    if den == 0:
        raise DegeneracyError("an adjacent angle bracket vanishes")
    return four_bracket(rows, a, b, c, d) / den
