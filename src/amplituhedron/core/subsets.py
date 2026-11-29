"""Subsets of ``{1, ..., n}``, cyclically shifted orders and the Gale order."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import combinations
from math import comb

from amplituhedron.core.types import Subset

__all__ = [
    "complement",
    "cyclic_intervals",
    "cyclic_shift_subset",
    "gale_leq",
    "k_subsets",
    "merge_sign",
    "rank_subset",
    "shifted_key",
    "shifted_sorted",
    "unrank_subset",
]


def k_subsets(n: int, k: int) -> list[Subset]:
    """All ``k``-subsets of ``1..n`` in lexicographic order.

    Examples
    --------
    >>> k_subsets(4, 2)
    [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    """
    return list(combinations(range(1, n + 1), k))


def rank_subset(I: Iterable[int], n: int) -> int:
    """Zero-based position of ``I`` in the lexicographic list of subsets of its size.

    Examples
    --------
    >>> rank_subset((2, 3), 4)
    3
    """
    I = tuple(sorted(I))
    k, r, prev = len(I), 0, 0
    for pos, x in enumerate(I):
        for y in range(prev + 1, x):
            r += comb(n - y, k - pos - 1)
        prev = x
    return r


def unrank_subset(r: int, n: int, k: int) -> Subset:
    """Inverse of :func:`rank_subset`.

    Examples
    --------
    >>> unrank_subset(3, 4, 2)
    (2, 3)
    """
    out: list[int] = []
    x = 1
    for pos in range(k):
        while True:
            block = comb(n - x, k - pos - 1)
            if r < block:
                out.append(x)
                x += 1
                break
            r -= block
            x += 1
    return tuple(out)


def complement(I: Iterable[int], n: int) -> Subset:
    """The complement of ``I`` in ``1..n``.

    Examples
    --------
    >>> complement((1, 3), 4)
    (2, 4)
    """
    inside = set(I)
    return tuple(x for x in range(1, n + 1) if x not in inside)


def cyclic_shift_subset(I: Iterable[int], n: int, s: int = 1) -> Subset:
    """Add ``s`` to every label modulo ``n`` and sort.

    Examples
    --------
    >>> cyclic_shift_subset((1, 4), 4)
    (1, 2)
    """
    return tuple(sorted((x - 1 + s) % n + 1 for x in I))


def shifted_key(r: int, n: int) -> Callable[[int], int]:
    """Sort key of the linear order ``r < r+1 < ... < n < 1 < ... < r-1``."""
    return lambda x: (x - r) % n


def shifted_sorted(I: Iterable[int], r: int, n: int) -> Subset:
    """Sort ``I`` in the ``r``-shifted order.

    Examples
    --------
    >>> shifted_sorted((1, 2, 4), 3, 4)
    (4, 1, 2)
    """
    return tuple(sorted(I, key=shifted_key(r, n)))


def gale_leq(I: Iterable[int], J: Iterable[int], r: int, n: int) -> bool:
    """Gale order: compare the ``r``-shifted sorted elements of ``I`` and ``J`` entry by entry.

    Examples
    --------
    >>> gale_leq((1, 2), (1, 3), 1, 4), gale_leq((1, 3), (1, 2), 1, 4)
    (True, False)
    """
    key = shifted_key(r, n)
    return all(a <= b for a, b in zip(sorted(key(x) for x in I), sorted(key(x) for x in J)))


def cyclic_intervals(n: int, k: int) -> list[Subset]:
    """The ``n`` cyclically consecutive ``k``-subsets, starting at ``1, 2, ..., n``.

    Examples
    --------
    >>> cyclic_intervals(4, 2)
    [(1, 2), (2, 3), (3, 4), (1, 4)]
    """
    return [tuple(sorted((i + t - 1) % n + 1 for t in range(k))) for i in range(1, n + 1)]


def merge_sign(I: Iterable[int], J: Iterable[int]) -> int:
    """Sign of the permutation sorting the concatenation ``I + J`` (``0`` if they intersect).

    Examples
    --------
    >>> merge_sign((1, 3), (2,)), merge_sign((1, 2), (2, 3))
    (-1, 0)
    """
    seq = [*I, *J]
    if len(set(seq)) != len(seq):
        return 0
    sign = 1
    for a in range(len(seq)):
        for b in range(a + 1, len(seq)):
            if seq[a] > seq[b]:
                sign = -sign
    return sign
