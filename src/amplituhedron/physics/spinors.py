r"""Spinor-helicity variables in split signature.

Everything is real (in practice rational).  Particle :math:`i` carries
:math:`\lambda_i = (\lambda_i^1, \lambda_i^2)` and :math:`\tilde\lambda_i`; brackets are

.. math:: \langle i j \rangle = \lambda_i^1 \lambda_j^2 - \lambda_i^2 \lambda_j^1, \qquad
          [i j] = \tilde\lambda_i^1 \tilde\lambda_j^2 - \tilde\lambda_i^2 \tilde\lambda_j^1 .

A momentum is the :math:`2 \times 2` bispinor :math:`p_i = \lambda_i \otimes \tilde\lambda_i`, and
:math:`p \cdot q = \tfrac12 (p_{11} q_{22} + p_{22} q_{11} - p_{12} q_{21} - p_{21} q_{12})`, so that
:math:`p \cdot p = \det p` and :math:`s_{ij} = (p_i + p_j)^2 = \langle i j \rangle [i j]`.
Particle labels are 1-based.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any

__all__ = ["add", "angle", "dot", "momentum", "sandwich", "scale", "schouten_check", "square"]

Bispinor = list[list[Any]]


def angle(lam: Sequence[Sequence[Any]], i: int, j: int) -> Any:
    r"""The bracket :math:`\langle i j \rangle`.

    Examples
    --------
    >>> angle([[1, 0], [1, 2]], 1, 2)
    2
    """
    return lam[i - 1][0] * lam[j - 1][1] - lam[i - 1][1] * lam[j - 1][0]


def square(lamt: Sequence[Sequence[Any]], i: int, j: int) -> Any:
    """The bracket ``[i j]``."""
    return angle(lamt, i, j)


def momentum(lam: Sequence[Sequence[Any]], lamt: Sequence[Sequence[Any]], i: int) -> Bispinor:
    r"""The bispinor :math:`p_i = \lambda_i \otimes \tilde\lambda_i`."""
    return [[lam[i - 1][a] * lamt[i - 1][b] for b in range(2)] for a in range(2)]


def dot(p: Sequence[Sequence[Any]], q: Sequence[Sequence[Any]]) -> Any:
    """The Lorentz product of two bispinors (``dot(p, p)`` is the determinant of ``p``)."""
    return Fraction(1, 2) * (p[0][0] * q[1][1] + p[1][1] * q[0][0] - p[0][1] * q[1][0] - p[1][0] * q[0][1])


def add(*ps: Sequence[Sequence[Any]]) -> Bispinor:
    """Sum of bispinors (the zero bispinor for no arguments)."""
    return [[sum((p[a][b] for p in ps), Fraction(0)) for b in range(2)] for a in range(2)]


def scale(c: Any, p: Sequence[Sequence[Any]]) -> Bispinor:
    """The bispinor ``c p``."""
    return [[c * p[a][b] for b in range(2)] for a in range(2)]


def schouten_check(lam: Sequence[Sequence[Any]], i: int, j: int, k: int, l: int) -> bool:
    r"""Check the Schouten identity for four spinors.

    :math:`\langle ij \rangle \langle kl \rangle + \langle ik \rangle \langle lj \rangle
    + \langle il \rangle \langle jk \rangle = 0`.
    """
    total = angle(lam, i, j) * angle(lam, k, l) + angle(lam, i, k) * angle(lam, l, j)
    return bool(total + angle(lam, i, l) * angle(lam, j, k) == 0)


def sandwich(
    lam: Sequence[Sequence[Any]], lamt: Sequence[Sequence[Any]], i: int, js: Iterable[int], l: int
) -> Any:
    r"""The sum :math:`\langle i | \sum_j p_j | l ] = \sum_j \langle i j \rangle [j l]`."""
    return sum((angle(lam, i, j) * square(lamt, j, l) for j in js), Fraction(0))
