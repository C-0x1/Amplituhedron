r"""Pluecker coordinates and the Pluecker relations.

A vector :math:`(p_I)` indexed by :math:`k`-subsets is the Pluecker vector of a point of
:math:`\mathrm{Gr}(k, n)` exactly when it satisfies the quadratic Pluecker relations.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.permutations import perm_sign
from amplituhedron.core.subsets import k_subsets
from amplituhedron.core.types import ExactMatrix, Subset
from amplituhedron.grassmannian.minors import maximal_minors

__all__ = [
    "extended",
    "is_plucker_vector",
    "matrix_from_plucker",
    "normalize",
    "plucker_coordinates",
    "plucker_relations",
    "relation_violations",
    "three_term_violations",
]
__features__ = ("R02",)

PluckerVector = Mapping[Subset, Fraction]


def plucker_coordinates(C: Any) -> dict[Subset, Fraction]:
    """The Pluecker vector of the row space of ``C`` (its maximal minors)."""
    return maximal_minors(C)


def normalize(p: PluckerVector) -> dict[Subset, Fraction]:
    """Divide by the first non-zero coordinate in lexicographic order."""
    lead = next((v for _, v in sorted(p.items()) if v != 0), None)
    if lead is None:
        raise DegeneracyError("the zero vector is not a Pluecker vector")
    return {I: Fraction(v) / lead for I, v in sorted(p.items())}


def extended(p: PluckerVector, seq: Sequence[int]) -> Fraction:
    """Value for an arbitrary index sequence: antisymmetric, zero on repeated labels.

    Examples
    --------
    >>> extended({(1, 2): Fraction(5)}, (2, 1))
    Fraction(-5, 1)
    """
    if len(set(seq)) != len(seq):
        return Fraction(0)
    return perm_sign(seq) * Fraction(p[tuple(sorted(seq))])


def three_term_violations(
    p: PluckerVector, n: int, k: int
) -> list[tuple[Subset, tuple[int, int, int, int], Fraction]]:
    r"""Three-term relations that fail.

    For every :math:`(k-2)`-subset :math:`S` and :math:`a<b<c<d` outside :math:`S` the relation is
    :math:`p_{Sab}p_{Scd} - p_{Sac}p_{Sbd} + p_{Sad}p_{Sbc} = 0`.

    Returns
    -------
    list
        Triples ``(S, (a, b, c, d), value)`` with non-zero value.
    """
    out = []
    for S in combinations(range(1, n + 1), k - 2):
        rest = [x for x in range(1, n + 1) if x not in S]
        for a, b, c, d in combinations(rest, 4):
            P = lambda x, y, S=S: extended(p, (*S, x, y))  # noqa: E731
            value = P(a, b) * P(c, d) - P(a, c) * P(b, d) + P(a, d) * P(b, c)
            if value != 0:
                out.append((S, (a, b, c, d), value))
    return out


def plucker_relations(n: int, k: int) -> Iterator[tuple[Subset, Subset]]:
    """Index pairs ``(A, B)`` of the general quadratic relations (``|A| = k-1``, ``|B| = k+1``)."""
    for A in combinations(range(1, n + 1), k - 1):
        for B in combinations(range(1, n + 1), k + 1):
            yield A, B


def relation_violations(p: PluckerVector, n: int, k: int) -> list[tuple[Subset, Subset, Fraction]]:
    r"""General Pluecker relations that fail.

    The relation for :math:`(A, B)` is
    :math:`\sum_{t=0}^{k} (-1)^t\, p_{A\,b_t}\; p_{B \setminus b_t} = 0`.
    """
    out = []
    for A, B in plucker_relations(n, k):
        value = sum(
            ((-1) ** t * extended(p, (*A, B[t])) * extended(p, B[:t] + B[t + 1 :]) for t in range(k + 1)),
            Fraction(0),
        )
        if value != 0:
            out.append((A, B, value))
    return out


def is_plucker_vector(p: PluckerVector, n: int, k: int) -> bool:
    """Return ``True`` when ``p`` is non-zero, complete and satisfies every Pluecker relation."""
    if set(p) != set(k_subsets(n, k)) or all(v == 0 for v in p.values()):
        return False
    return not relation_violations(p, n, k)


def matrix_from_plucker(p: PluckerVector, n: int, k: int) -> ExactMatrix:
    r"""A matrix whose Pluecker vector is proportional to ``p``.

    With :math:`I` the first subset with :math:`p_I \neq 0`, entry :math:`(r, j)` is
    :math:`p_{I[i_r \to j]} / p_I`, which is the representative with the identity in columns :math:`I`.
    """
    I = next((J for J, v in sorted(p.items()) if v != 0), None)
    if I is None:
        raise DegeneracyError("the zero vector is not a Pluecker vector")
    lead = Fraction(p[I])
    return [[extended(p, (*I[:r], j, *I[r + 1 :])) / lead for j in range(1, n + 1)] for r in range(k)]
