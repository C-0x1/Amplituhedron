"""Matroids given by their sets of bases, as they arise from matrices."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from amplituhedron.core.subsets import complement, cyclic_shift_subset, k_subsets
from amplituhedron.core.types import Subset
from amplituhedron.grassmannian.minors import maximal_minors

__all__ = [
    "bases_from_matrix",
    "coloops",
    "dual_bases",
    "is_matroid",
    "loops",
    "rank_of",
    "restrict_bases",
    "shift_bases",
    "uniform_bases",
]
__features__ = ("R15",)

Bases = frozenset[Subset]


def bases_from_matrix(C: Any) -> Bases:
    """The subsets whose maximal minor does not vanish.

    Examples
    --------
    >>> sorted(bases_from_matrix([[1, 1, 0, 0], [0, 0, 1, 1]]))
    [(1, 3), (1, 4), (2, 3), (2, 4)]
    """
    return frozenset(I for I, v in maximal_minors(C).items() if v != 0)


def rank_of(bases: Iterable[Subset], S: Iterable[int]) -> int:
    """Rank of the set ``S``: the largest intersection with a basis."""
    inside = set(S)
    return max(len(inside & set(B)) for B in bases)


def loops(bases: Iterable[Subset], n: int) -> list[int]:
    """Elements contained in no basis."""
    used = {x for B in bases for x in B}
    return [i for i in range(1, n + 1) if i not in used]


def coloops(bases: Iterable[Subset], n: int) -> list[int]:
    """Elements contained in every basis."""
    all_bases = list(bases)
    return [i for i in range(1, n + 1) if all(i in B for B in all_bases)]


def is_matroid(bases: Iterable[Subset]) -> bool:
    """Check non-emptiness and the basis exchange axiom."""
    family = {frozenset(B) for B in bases}
    if not family or len({len(B) for B in family}) != 1:
        return False
    for A in family:
        for B in family:
            for a in A - B:
                if not any((A - {a}) | {b} in family for b in B - A):
                    return False
    return True


def dual_bases(bases: Iterable[Subset], n: int) -> Bases:
    """Bases of the dual matroid (complements)."""
    return frozenset(complement(B, n) for B in bases)


def shift_bases(bases: Iterable[Subset], n: int, s: int = 1) -> Bases:
    """Relabel every element ``i`` as ``i + s`` modulo ``n``."""
    return frozenset(cyclic_shift_subset(B, n, s) for B in bases)


def restrict_bases(bases: Iterable[Subset], S: Iterable[int]) -> Bases:
    """Bases of the restriction to ``S`` (labels are kept)."""
    inside = set(S)
    traces = {tuple(sorted(inside & set(B))) for B in bases}
    top = max(len(t) for t in traces)
    return frozenset(t for t in traces if len(t) == top)


def uniform_bases(k: int, n: int) -> Bases:
    """Bases of the uniform matroid: all ``k``-subsets of ``1..n``."""
    return frozenset(k_subsets(n, k))
