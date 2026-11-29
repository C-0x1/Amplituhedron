r"""Schubert problems for lines in projective three-space.

Four lines in general position are met by exactly two lines (possibly complex).  In momentum-twistor
space the two solutions for the lines :math:`(i{-}1\, i), (j{-}1\, j), (k{-}1\, k), (l{-}1\, l)` are the
leading singularities of the four-mass box, and the discriminant of the problem is, up to a positive
factor, :math:`(1 - u - v)^2 - 4 u v` in the cross-ratios of the box.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.types import ExactMatrix, to_exact, to_fraction

__all__ = [
    "count_real_solutions",
    "four_mass_discriminant",
    "incidence",
    "leading_singularity_one_loop",
    "lines_meeting_four",
]


def _line(L: Any) -> ExactMatrix:
    rows = to_exact(L)
    if len(rows) != 2 or len(rows[0]) != 4:
        raise DimensionError("a line of projective three-space is a 2 x 4 matrix")
    return rows


def _bilinear(L1: ExactMatrix, L2: ExactMatrix, L: ExactMatrix) -> tuple[Fraction, ...]:
    """Coefficients ``(c0, c1, c2, c3)`` of ``<A B L> = c0 + c1 a + c2 b + c3 a b``."""
    return tuple(det([L1[p], L2[q], *L]) for p, q in ((0, 0), (1, 0), (0, 1), (1, 1)))


def lines_meeting_four(L1: Any, L2: Any, L3: Any, L4: Any) -> dict[str, Any]:
    """The lines meeting four given lines.

    Points ``A = P + a Q`` on the first line and ``B = R + b S`` on the second are sought with
    ``<A B L3> = <A B L4> = 0``, which leads to a quadratic equation for ``a``.  The result holds
    the ``discriminant`` of that quadratic and the ``solutions``, each a pair of rows ``[A, B]``:
    exact rationals when the discriminant is a rational square, otherwise sympy numbers with a
    square root (complex for a negative discriminant).  The spanning points of the first two
    lines are changed automatically when a solution would lie at infinity of the
    parameterisation; the discriminant is defined up to a positive square factor.

    Raises
    ------
    DegeneracyError
        If the four lines are not in general position.
    """
    lines = [_line(L) for L in (L1, L2, L3, L4)]
    for shift in (0, 1, 2, 3, 5):
        first = [[x + shift * y for x, y in zip(*lines[0])], [y - shift * x for x, y in zip(*lines[0])]]
        second = [[x + shift * y for x, y in zip(*lines[1])], [y - shift * x for x, y in zip(*lines[1])]]
        found = _solve(first, second, lines[2], lines[3])
        if found is not None:
            return found
    raise DegeneracyError("the four lines are not in general position")


def _solve(P: ExactMatrix, Q: ExactMatrix, L3: ExactMatrix, L4: ExactMatrix) -> dict[str, Any] | None:
    c, d = _bilinear(P, Q, L3), _bilinear(P, Q, L4)
    q2 = d[1] * c[3] - d[3] * c[1]
    q1 = d[0] * c[3] + d[1] * c[2] - d[2] * c[1] - d[3] * c[0]
    q0 = d[0] * c[2] - d[2] * c[0]
    if q2 == 0:
        return None
    discriminant = q1 * q1 - 4 * q2 * q0
    root = sympy.sqrt(sympy.Rational(discriminant.numerator, discriminant.denominator))
    exact = bool(root.is_Rational)
    cs = [sympy.Rational(v.numerator, v.denominator) for v in c]
    solutions = []
    for sign in (1, -1):
        a = (-sympy.Rational(q1.numerator, q1.denominator) + sign * root) / (
            2 * sympy.Rational(q2.numerator, q2.denominator)
        )
        denominator = sympy.simplify(cs[2] + cs[3] * a)
        if denominator == 0:
            return None
        a = sympy.nsimplify(sympy.simplify(a))
        b = sympy.nsimplify(sympy.simplify(-(cs[0] + cs[1] * a) / denominator))
        point_a = [sympy.simplify(x + a * y) for x, y in zip(_sym(P[0]), _sym(P[1]))]
        point_b = [sympy.simplify(x + b * y) for x, y in zip(_sym(Q[0]), _sym(Q[1]))]
        if exact:
            solutions.append([[to_fraction(v) for v in point_a], [to_fraction(v) for v in point_b]])
        else:
            solutions.append([point_a, point_b])
    return {"discriminant": discriminant, "solutions": solutions, "exact": exact, "real": discriminant >= 0}


def _sym(row: list[Fraction]) -> list[Any]:
    return [sympy.Rational(v.numerator, v.denominator) for v in row]


def incidence(solution: Any, L: Any) -> Any:
    """The determinant ``<A B L>`` of a solution line with a given line (zero when they meet)."""
    rows = [list(r) for r in solution] + [_sym(r) for r in _line(L)]
    return sympy.simplify(sympy.Matrix([[sympy.sympify(v) for v in r] for r in rows]).det())


def four_mass_discriminant(u: Any, v: Any) -> Fraction:
    r"""The discriminant :math:`(1 - u - v)^2 - 4 u v` of the four-mass box.

    Examples
    --------
    >>> four_mass_discriminant("1/9", "1/9")
    Fraction(5, 9)
    """
    a, b = to_fraction(u), to_fraction(v)
    return (1 - a - b) ** 2 - 4 * a * b


def count_real_solutions(L1: Any, L2: Any, L3: Any, L4: Any) -> int:
    """Number of real lines meeting the four given lines: 2, 1 (double) or 0."""
    discriminant = lines_meeting_four(L1, L2, L3, L4)["discriminant"]
    return 2 if discriminant > 0 else (1 if discriminant == 0 else 0)


def leading_singularity_one_loop(Z: Any, i: int, j: int, k: int, l: int) -> dict[str, Any]:
    """The Schubert problem for four lines of momentum twistors.

    The lines are ``(i-1, i)``, ``(j-1, j)``, ``(k-1, k)`` and ``(l-1, l)`` with cyclic labels.

    References
    ----------
    [ArkaniHamedEtAl2011], [Hodges2013]
    """
    rows = to_exact(Z)
    n = len(rows)
    lines = [[rows[(a - 2) % n], rows[(a - 1) % n]] for a in (i, j, k, l)]
    return lines_meeting_four(*lines)
