"""Exact checks of the linear relations among colour-ordered tree amplitudes.

The relations hold for every tree amplitude; here they are verified on Parke–Taylor factors
(MHV amplitudes divided by the common factor ``<i j>^4``) at given kinematics.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import factorial
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.physics.kinematics import Kinematics
from amplituhedron.physics.parke_taylor import pt_factor

__all__ = [
    "bcj_fundamental",
    "count_independent",
    "cyclicity",
    "kleiss_kuijf",
    "reflection",
    "run_all",
    "shuffles",
    "u1_decoupling",
]
__features__ = ("R32",)


def _result(name: str, lhs: Fraction, rhs: Fraction, references: tuple[str, ...]) -> Result[bool]:
    details = {"lhs": lhs, "rhs": rhs}
    return Result(lhs == rhs, Provenance(Status.EXACT, name, references=references, details=details))


def shuffles(a: Sequence[int], b: Sequence[int]) -> list[tuple[int, ...]]:
    """All interleavings of two sequences that keep the order within each.

    Examples
    --------
    >>> shuffles((1,), (2, 3))
    [(1, 2, 3), (2, 1, 3), (2, 3, 1)]
    """
    if not a or not b:
        return [tuple(a) + tuple(b)]
    first = [(a[0], *rest) for rest in shuffles(a[1:], b)]
    return first + [(b[0], *rest) for rest in shuffles(a, b[1:])]


def cyclicity(kin: Kinematics) -> Result[bool]:
    """Check ``A(1, 2, ..., n) == A(2, ..., n, 1)``."""
    order = tuple(range(1, kin.n + 1))
    return _result("cyclicity", pt_factor(kin, order), pt_factor(kin, order[1:] + order[:1]), ())


def reflection(kin: Kinematics) -> Result[bool]:
    """Check ``A(n, ..., 1) == (-1)^n A(1, ..., n)``."""
    order = tuple(range(1, kin.n + 1))
    return _result("reflection", pt_factor(kin, order[::-1]), (-1) ** kin.n * pt_factor(kin, order), ())


def u1_decoupling(kin: Kinematics) -> Result[bool]:
    """Check that the sum over all insertions of particle 1 among the others vanishes."""
    rest = tuple(range(2, kin.n + 1))
    total = sum((pt_factor(kin, (*rest[:p], 1, *rest[p:])) for p in range(1, kin.n)), Fraction(0))
    return _result("U(1) decoupling", total, Fraction(0), ("KleissKuijf1989",))


def kleiss_kuijf(kin: Kinematics, alpha: Sequence[int], beta: Sequence[int]) -> Result[bool]:
    r"""Check the Kleiss–Kuijf relation.

    :math:`A(1, \alpha, n, \beta) = (-1)^{|\beta|} \sum_{\sigma} A(1, \sigma, n)` over the shuffles
    :math:`\sigma` of :math:`\alpha` with the reverse of :math:`\beta`.

    References
    ----------
    [KleissKuijf1989]
    """
    n = kin.n
    if sorted((*alpha, *beta)) != list(range(2, n)):
        raise ValidationError(f"alpha and beta must partition the labels 2..{n - 1}")
    lhs = pt_factor(kin, (1, *alpha, n, *beta))
    terms = (pt_factor(kin, (1, *sigma, n)) for sigma in shuffles(tuple(alpha), tuple(beta)[::-1]))
    rhs = (-1) ** len(tuple(beta)) * sum(terms, Fraction(0))
    return _result("Kleiss-Kuijf relation", lhs, rhs, ("KleissKuijf1989",))


def bcj_fundamental(kin: Kinematics) -> Result[bool]:
    r"""Check the fundamental BCJ relation.

    :math:`\sum_{i=3}^{n} \bigl( \sum_{j=3}^{i} s_{2j} \bigr) A(1, 3, \dots, i, 2, i{+}1, \dots, n) = 0`.

    References
    ----------
    [BernCarrascoJohansson2008]
    """
    n = kin.n
    total = Fraction(0)
    for i in range(3, n + 1):
        weight = sum((kin.mandelstam(2, j) for j in range(3, i + 1)), Fraction(0))
        order = (1, *range(3, i + 1), 2, *range(i + 1, n + 1))
        total += weight * pt_factor(kin, order)
    return _result("fundamental BCJ relation", total, Fraction(0), ("BernCarrascoJohansson2008",))


def count_independent(n: int) -> dict[str, int]:
    """Numbers of independent amplitudes after cyclicity, Kleiss–Kuijf and BCJ relations."""
    if n < 3:
        raise ValidationError(f"need n >= 3, got {n}")
    return {"cyclic": factorial(n - 1), "kk": factorial(n - 2), "bcj": factorial(n - 3)}


def run_all(kin: Kinematics) -> dict[str, Any]:
    """Run every relation at the given kinematics (Kleiss–Kuijf with one label in ``alpha``)."""
    out: dict[str, Any] = {
        "cyclicity": cyclicity(kin),
        "reflection": reflection(kin),
        "u1_decoupling": u1_decoupling(kin),
        "bcj_fundamental": bcj_fundamental(kin),
    }
    if kin.n >= 4:
        out["kleiss_kuijf"] = kleiss_kuijf(kin, (2,), tuple(range(3, kin.n)))
    out["all_hold"] = all(r.value for r in out.values())
    return out
