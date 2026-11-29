r"""Parke–Taylor factors and MHV amplitudes.

The colour-ordered MHV amplitude with negative-helicity gluons :math:`i, j` is

.. math::

   A(1, \dots, n) = \frac{\langle i j \rangle^4}
                         {\langle 1 2 \rangle \langle 2 3 \rangle \cdots \langle n 1 \rangle}

(coupling constants and the momentum-conserving delta function stripped).
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.physics.kinematics import Kinematics

__all__ = ["anti_mhv_amplitude", "mhv_amplitude", "mhv_symbolic", "pt_factor"]


def _order(kin: Kinematics, order: Sequence[int] | None) -> tuple[int, ...]:
    labels = tuple(range(1, kin.n + 1)) if order is None else tuple(order)
    if sorted(labels) != list(range(1, kin.n + 1)):
        raise ValidationError(f"{labels} is not an ordering of the particles 1..{kin.n}")
    return labels


def pt_factor(kin: Kinematics, order: Sequence[int] | None = None) -> Fraction:
    r"""The Parke–Taylor factor of an ordering :math:`\sigma`.

    It is :math:`1 / (\langle \sigma_1 \sigma_2 \rangle \cdots \langle \sigma_n \sigma_1 \rangle)`.

    References
    ----------
    [ParkeTaylor1986]
    """
    labels = _order(kin, order)
    den = Fraction(1)
    for a, b in zip(labels, labels[1:] + labels[:1]):
        den *= kin.angle(a, b)
    if den == 0:
        raise DegeneracyError("an angle bracket of the ordering vanishes")
    return 1 / den


def mhv_amplitude(kin: Kinematics, i: int, j: int, order: Sequence[int] | None = None) -> Fraction:
    """The MHV amplitude with negative helicities ``i`` and ``j`` in the given colour ordering."""
    return kin.angle(i, j) ** 4 * pt_factor(kin, order)


def anti_mhv_amplitude(kin: Kinematics, i: int, j: int, order: Sequence[int] | None = None) -> Fraction:
    r"""The amplitude with exactly two positive helicities ``i`` and ``j``.

    It equals :math:`(-1)^n [i j]^4 / ([1 2] [2 3] \cdots [n 1])`; the sign belongs to the
    convention :math:`s_{ij} = \langle i j \rangle [i j]` used here and agrees with the
    Berends–Giele recursion.
    """
    labels = _order(kin, order)
    den = Fraction(1)
    for a, b in zip(labels, labels[1:] + labels[:1]):
        den *= kin.square(a, b)
    if den == 0:
        raise DegeneracyError("a square bracket of the ordering vanishes")
    return (-1) ** kin.n * kin.square(i, j) ** 4 / den


def mhv_symbolic(n: int, i: int, j: int) -> Any:
    """The MHV amplitude in sympy symbols ``a_p_q`` standing for the brackets ``<p q>`` with ``p < q``."""

    def a(p: int, q: int) -> Any:
        return sympy.Symbol(f"a_{p}_{q}") if p < q else -sympy.Symbol(f"a_{q}_{p}")

    den = sympy.Integer(1)
    for p in range(1, n + 1):
        den *= a(p, p % n + 1)
    return a(i, j) ** 4 / den
