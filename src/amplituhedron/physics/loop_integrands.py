r"""One-loop MHV integrands in momentum-twistor space.

The integrand of the :math:`n`-point one-loop MHV amplitude, as a function of the line
:math:`AB` (a :math:`2 \times 4` matrix), is the canonical function of the :math:`k = 2`,
:math:`m = 2` amplituhedron with the momentum twistors as external data.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.types import to_exact
from amplituhedron.forms.amplituhedron_m2 import omega_m2
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.membership import boundary_brackets, in_interior

__all__ = [
    "four_point_one_loop",
    "in_one_loop_amplituhedron",
    "mhv_one_loop_integrand",
    "two_loop_four_point_positivity",
]


def _line(AB: Any, Z: Any) -> tuple[Any, Any]:
    A, B = to_exact(AB), to_exact(Z)
    if len(A) != 2 or len(A[0]) != 4 or len(B[0]) != 4:
        raise ValidationError("a line is a 2 x 4 matrix and momentum twistors have four components")
    return A, B


def mhv_one_loop_integrand(AB: Any, Z: Any) -> Fraction:
    """The one-loop MHV integrand at the line ``AB``: the sum of the kermit terms (exact).

    References
    ----------
    [ArkaniHamedTrnka2014], [ArkaniHamedEtAl2011]
    """
    A, B = _line(AB, Z)
    return omega_m2(A, B).value


def four_point_one_loop(AB: Any, Z: Any) -> Fraction:
    r"""The four-point one-loop integrand.

    .. math::

       \frac{\langle 1234 \rangle^2}
            {\langle AB\,12 \rangle \langle AB\,23 \rangle \langle AB\,34 \rangle \langle AB\,14 \rangle}

    The last bracket is written with the labels ``1, 4`` so that every factor is positive (after
    a common choice of orientation of the line) inside the one-loop amplituhedron.
    """
    A, B = _line(AB, Z)
    if len(B) != 4:
        raise ValidationError("this formula is for four particles")
    den = Fraction(1)
    for labels in ((1, 2), (2, 3), (3, 4), (1, 4)):
        den *= bracket(A, B, labels)
    if den == 0:
        raise DegeneracyError("the line meets one of the lines (i, i+1)")
    return det(B) ** 2 / den


def in_one_loop_amplituhedron(AB: Any, Z: Any) -> bool:
    """Sign-flip test for the line ``AB`` (the ``m = 2`` test with ``k = 2``)."""
    A, B = _line(AB, Z)
    return in_interior(A, B, 2)


def two_loop_four_point_positivity(AB: Any, CD: Any, Z: Any) -> bool:
    r"""Positivity conditions of the two-loop four-point amplituhedron (experimental).

    Both lines must pass the one-loop test and, after orienting each line so that its brackets
    :math:`\langle AB\, i\, i{+}1 \rangle` are positive, :math:`\langle AB\, CD \rangle > 0`.
    This sign description is experimental here: it is stated for images of positive matrices
    and is not validated against an independent implementation.
    """
    A, B = _line(AB, Z)
    C, _ = _line(CD, Z)
    if len(B) != 4:
        raise ValidationError("this test is for four particles")
    if not (in_interior(A, B, 2) and in_interior(C, B, 2)):
        return False
    oriented = []
    for line in (A, C):
        first = next(iter(boundary_brackets(line, B, 2).values()))
        oriented.append(line if first > 0 else [[-x for x in line[0]], line[1]])
    return det(oriented[0] + oriented[1]) > 0
