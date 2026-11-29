r"""Berends–Giele recursion for colour-ordered tree gluon amplitudes (exact).

Currents are bispinors.  With :math:`P` the momentum of a current,

.. math::

   J(i..j) = \frac{1}{P_{i..j}^2} \Bigl( \sum_s [J(i..s), J(s{+}1..j)]
             + \sum_{s<t} \{ J(i..s), J(s{+}1..t), J(t{+}1..j) \} \Bigr),

.. math::

   [J_1, J_2] = 2 (P_2 \cdot J_1) J_2 - 2 (P_1 \cdot J_2) J_1 + (J_1 \cdot J_2)(P_1 - P_2), \qquad
   \{J_1, J_2, J_3\} = 2 (J_1 \cdot J_3) J_2 - (J_1 \cdot J_2) J_3 - (J_2 \cdot J_3) J_1 ,

and the amplitude is :math:`\epsilon_n` contracted with the numerator of the current of
:math:`1, \dots, n-1`.  Polarisations carry no factors of :math:`\sqrt 2`; with this normalisation
the recursion gives one half of the Parke–Taylor formula for MHV amplitudes, and
:func:`standard_amplitude` multiplies by two.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.physics.kinematics import Kinematics
from amplituhedron.physics.spinors import add, dot, scale

__all__ = ["gauge_check", "gluon_amplitude", "nmhv_split_six", "polarization", "standard_amplitude"]
__features__ = ("R37",)

Reference = tuple[tuple[Any, Any], tuple[Any, Any]]
DEFAULT_REFERENCE: Reference = ((Fraction(3), Fraction(7)), (Fraction(5), Fraction(-2)))


def polarization(kin: Kinematics, i: int, h: int, ref: Reference | None = None) -> list[list[Fraction]]:
    r"""Polarisation bispinor of gluon ``i`` with helicity ``h = +1`` or ``-1``.

    :math:`\epsilon_+ = r \otimes \tilde\lambda_i / \langle r\, i \rangle` and
    :math:`\epsilon_- = \lambda_i \otimes \tilde r / [i\, \tilde r]` for reference spinors
    ``ref = (r, rt)``.
    """
    r, rt = DEFAULT_REFERENCE if ref is None else ref
    lam, lamt = kin.lam[i - 1], kin.lamt[i - 1]
    if h > 0:
        den = r[0] * lam[1] - r[1] * lam[0]
        pair = (r, lamt)
    else:
        den = lamt[0] * rt[1] - lamt[1] * rt[0]
        pair = (lam, rt)
    if den == 0:
        raise DegeneracyError(f"the reference spinor is proportional to a spinor of particle {i}")
    return [[Fraction(pair[0][a]) * pair[1][b] / den for b in range(2)] for a in range(2)]


def gluon_amplitude(kin: Kinematics, helicities: Sequence[int], ref: Reference | None = None) -> Fraction:
    """The amplitude ``A(1^h1, ..., n^hn)`` in the normalisation of the recursion (exact).

    References
    ----------
    [BerendsGiele1988]
    """
    n = kin.n
    hel = tuple(helicities)
    if len(hel) != n or any(h not in (1, -1) for h in hel):
        raise ValidationError(f"need {n} helicities, each +1 or -1")
    P: dict[tuple[int, int], Any] = {}
    J: dict[tuple[int, int], Any] = {}
    for i in range(n):
        P[(i, i)] = kin.momentum(i + 1)
        J[(i, i)] = polarization(kin, i + 1, hel[i], ref)

    def numerator(i: int, j: int) -> Any:
        total = add()
        for s in range(i, j):
            J1, J2, P1, P2 = J[(i, s)], J[(s + 1, j)], P[(i, s)], P[(s + 1, j)]
            total = add(
                total,
                scale(2 * dot(P2, J1), J2),
                scale(-2 * dot(P1, J2), J1),
                scale(dot(J1, J2), add(P1, scale(-1, P2))),
            )
            for t in range(s + 1, j):
                J2, J3 = J[(s + 1, t)], J[(t + 1, j)]
                total = add(
                    total, scale(2 * dot(J1, J3), J2), scale(-dot(J1, J2), J3), scale(-dot(J2, J3), J1)
                )
        return total

    for size in range(2, n - 1):
        for i in range(n - size):
            j = i + size - 1
            P[(i, j)] = add(P[(i, i)], P[(i + 1, j)])
            invariant = dot(P[(i, j)], P[(i, j)])
            if invariant == 0:
                raise DegeneracyError(f"the invariant of particles {i + 1}..{j + 1} vanishes")
            J[(i, j)] = scale(1 / invariant, numerator(i, j))
    return Fraction(dot(J[(n - 1, n - 1)], numerator(0, n - 2)))


def standard_amplitude(kin: Kinematics, helicities: Sequence[int], ref: Reference | None = None) -> Fraction:
    """The amplitude in the normalisation of the Parke–Taylor formula (twice the recursion value)."""
    return 2 * gluon_amplitude(kin, helicities, ref)


def gauge_check(kin: Kinematics, helicities: Sequence[int], ref2: Reference) -> bool:
    """Check that the amplitude does not depend on the reference spinors (exact)."""
    return gluon_amplitude(kin, helicities) == gluon_amplitude(kin, helicities, ref2)


def nmhv_split_six(kin: Kinematics) -> Fraction:
    r"""Closed form of the split-helicity amplitude :math:`A(1^-, 2^-, 3^-, 4^+, 5^+, 6^+)`.

    .. math::

       A = - \frac{1}{\langle 5 | 3{+}4 | 2 ]} \left(
           \frac{\langle 1 | 2{+}3 | 4 ]^3}{[2 3] [3 4] \langle 5 6 \rangle \langle 6 1 \rangle s_{234}}
         + \frac{\langle 3 | 4{+}5 | 6 ]^3}{[6 1] [1 2] \langle 3 4 \rangle \langle 4 5 \rangle s_{345}}
         \right)

    with :math:`\langle a | b{+}c | d ] = \langle a b \rangle [b d] + \langle a c \rangle [c d]`.

    References
    ----------
    [ManganoParkeXu1988], [Dixon1996]
    """
    if kin.n != 6:
        raise ValidationError("this formula is for six particles")

    def sw(a: int, b: int, c: int, d: int) -> Fraction:
        return kin.angle(a, b) * kin.square(b, d) + kin.angle(a, c) * kin.square(c, d)

    first = sw(1, 2, 3, 4) ** 3 / (
        kin.square(2, 3) * kin.square(3, 4) * kin.angle(5, 6) * kin.angle(6, 1) * kin.mandelstam(2, 3, 4)
    )
    second = sw(3, 4, 5, 6) ** 3 / (
        kin.square(6, 1) * kin.square(1, 2) * kin.angle(3, 4) * kin.angle(4, 5) * kin.mandelstam(3, 4, 5)
    )
    return -(first + second) / sw(5, 3, 4, 2)
