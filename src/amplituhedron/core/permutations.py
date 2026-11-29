"""Permutations of ``1..n`` in one-line notation (1-based tuples)."""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["compose", "cycles", "inverse_perm", "inversions", "is_permutation", "perm_sign"]


def inversions(seq: Sequence[int]) -> int:
    """Number of pairs ``a < b`` with ``seq[a] > seq[b]``.

    Examples
    --------
    >>> inversions((3, 1, 2))
    2
    """
    return sum(1 for a in range(len(seq)) for b in range(a + 1, len(seq)) if seq[a] > seq[b])


def perm_sign(seq: Sequence[int]) -> int:
    """Sign of the permutation that sorts a sequence of distinct entries.

    Examples
    --------
    >>> perm_sign((2, 1, 3))
    -1
    """
    return -1 if inversions(seq) % 2 else 1


def is_permutation(p: Sequence[int]) -> bool:
    """Return ``True`` when ``p`` is a permutation of ``1..len(p)``."""
    return sorted(p) == list(range(1, len(p) + 1))


def compose(p: Sequence[int], q: Sequence[int]) -> tuple[int, ...]:
    """The composition ``(p o q)(i) = p(q(i))``.

    Examples
    --------
    >>> compose((2, 3, 1), (2, 3, 1))
    (3, 1, 2)
    """
    return tuple(p[q[i] - 1] for i in range(len(q)))


def inverse_perm(p: Sequence[int]) -> tuple[int, ...]:
    """The inverse permutation.

    Examples
    --------
    >>> inverse_perm((2, 3, 1))
    (3, 1, 2)
    """
    out = [0] * len(p)
    for i, v in enumerate(p, 1):
        out[v - 1] = i
    return tuple(out)


def cycles(p: Sequence[int]) -> list[tuple[int, ...]]:
    """Cycle decomposition, each cycle starting at its smallest element.

    Examples
    --------
    >>> cycles((2, 1, 3))
    [(1, 2), (3,)]
    """
    seen: set[int] = set()
    out: list[tuple[int, ...]] = []
    for start in range(1, len(p) + 1):
        if start in seen:
            continue
        cycle = [start]
        seen.add(start)
        nxt = p[start - 1]
        while nxt != start:
            cycle.append(nxt)
            seen.add(nxt)
            nxt = p[nxt - 1]
        out.append(tuple(cycle))
    return out
