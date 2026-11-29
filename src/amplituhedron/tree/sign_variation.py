"""Sign variation of real sequences.

``var`` counts sign changes after deleting zeros; ``var_bar`` is the largest number of sign changes
that can be reached by giving each zero a sign.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["flip_positions", "sign_pattern", "var", "var_bar"]


def var(seq: Sequence[Any]) -> int:
    """Number of sign changes, ignoring zeros.

    Examples
    --------
    >>> var([1, 0, -2, 3]), var([0, 1, 1])
    (2, 0)
    """
    signs = [1 if x > 0 else -1 for x in seq if x != 0]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def var_bar(seq: Sequence[Any]) -> int:
    """Maximum number of sign changes over all choices of signs for the zero entries.

    Examples
    --------
    >>> var_bar([0, 1, 1]), var_bar([1, 0, 0, 1])
    (1, 2)
    """
    best: dict[int, int] = {}
    for i, x in enumerate(seq):
        options = (1, -1) if x == 0 else ((1,) if x > 0 else (-1,))
        best = {s: (0 if i == 0 else max(best[p] + (p != s) for p in best)) for s in options}
    return max(best.values()) if best else 0


def sign_pattern(seq: Sequence[Any]) -> str:
    """The signs as a string of ``+``, ``-`` and ``0``.

    Examples
    --------
    >>> sign_pattern([2, 5, 0, -1])
    '++0-'
    """
    return "".join("0" if x == 0 else ("+" if x > 0 else "-") for x in seq)


def flip_positions(seq: Sequence[Any]) -> list[int]:
    """Indices (0-based) of the non-zero entries whose sign differs from the previous non-zero entry.

    Examples
    --------
    >>> flip_positions([1, 0, -2, 3])
    [2, 3]
    """
    out, last = [], 0
    for i, x in enumerate(seq):
        if x == 0:
            continue
        s = 1 if x > 0 else -1
        if last and s != last:
            out.append(i)
        last = s
    return out
