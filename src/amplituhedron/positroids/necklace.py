r"""Grassmann necklaces.

The necklace of a positroid is the sequence :math:`(I_1, \dots, I_n)` where :math:`I_r` is the
lexicographically minimal basis for the order :math:`r < r+1 < \dots < n < 1 < \dots < r-1`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from amplituhedron.core.subsets import shifted_key
from amplituhedron.core.types import Subset
from amplituhedron.positroids.affine import AffinePermutation, as_affine

__all__ = ["affine_from_necklace", "is_necklace", "necklace_from_affine", "necklace_from_bases"]
__features__ = ("R11",)

Necklace = tuple[Subset, ...]


def necklace_from_affine(f: Any) -> Necklace:
    r"""The necklace :math:`I_r = \{ f(a) \bmod n : a < r \le f(a) \}` of a cell.

    Examples
    --------
    >>> necklace_from_affine((3, 4, 5, 6))
    ((1, 2), (2, 3), (3, 4), (1, 4))
    """
    g = as_affine(f)
    n = g.n
    out = []
    for r in range(1, n + 1):
        I = set()
        for i in range(1, n + 1):
            fa = g.values[i - 1] if i < r else g.values[i - 1] - n
            if fa >= r:
                I.add((fa - 1) % n + 1)
        out.append(tuple(sorted(I)))
    return tuple(out)


def necklace_from_bases(bases: Iterable[Subset], n: int) -> Necklace:
    """The necklace of a matroid given by its bases."""
    family = list(bases)
    out = []
    for r in range(1, n + 1):
        key = shifted_key(r, n)
        best = min(family, key=lambda B: sorted(key(x) for x in B))
        out.append(tuple(sorted(best)))
    return tuple(out)


def affine_from_necklace(neck: Sequence[Subset]) -> AffinePermutation:
    """The bounded affine permutation of a necklace."""
    n = len(neck)
    values = []
    for i in range(1, n + 1):
        I, J = set(neck[i - 1]), set(neck[i % n])
        if i not in I:
            values.append(i)
        elif i in J:
            values.append(i + n)
        else:
            (j,) = J - I
            values.append(j if j > i else j + n)
    return AffinePermutation(tuple(values))


def is_necklace(neck: Sequence[Subset]) -> bool:
    """Check the necklace axioms.

    All sets have one size; if ``r`` lies in ``I_r`` then ``I_{r+1}`` contains ``I_r`` without
    ``r``, otherwise ``I_{r+1}`` equals ``I_r``.
    """
    n = len(neck)
    if n == 0 or len({len(I) for I in neck}) != 1:
        return False
    for r in range(1, n + 1):
        I, J = set(neck[r - 1]), set(neck[r % n])
        if r in I:
            if not (I - {r}) <= J:
                return False
        elif I != J:
            return False
    return True
