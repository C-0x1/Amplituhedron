"""Oh's theorem: a positroid is determined by its Grassmann necklace."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import cache
from typing import Any

from amplituhedron.core.subsets import gale_leq, k_subsets
from amplituhedron.core.types import Subset
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.matroid import is_matroid
from amplituhedron.positroids.necklace import necklace_from_affine, necklace_from_bases

__all__ = ["bases_from_necklace", "bases_of_cell", "is_positroid", "positroid_envelope"]


def bases_from_necklace(neck: Sequence[Subset]) -> frozenset[Subset]:
    r"""Bases of the positroid with the given necklace.

    A subset :math:`B` is a basis exactly when :math:`I_r \le_r B` in the :math:`r`-shifted Gale
    order for every :math:`r`.

    Notes
    -----
    Status: theorem.

    References
    ----------
    [Oh2011]
    """
    n, k = len(neck), len(neck[0])
    return frozenset(
        B for B in k_subsets(n, k) if all(gale_leq(neck[r - 1], B, r, n) for r in range(1, n + 1))
    )


@cache
def _bases_of(f: AffinePermutation) -> frozenset[Subset]:
    return bases_from_necklace(necklace_from_affine(f))


def bases_of_cell(f: Any) -> frozenset[Subset]:
    """Bases of the positroid of a cell.

    Examples
    --------
    >>> sorted(bases_of_cell((2, 5, 4, 7)))
    [(1, 3), (1, 4), (2, 3), (2, 4)]
    """
    return _bases_of(as_affine(f))


def positroid_envelope(bases: Iterable[Subset], n: int) -> frozenset[Subset]:
    """Bases of the positroid that has the same necklace as the given matroid."""
    return bases_from_necklace(necklace_from_bases(bases, n))


def is_positroid(bases: Iterable[Subset], n: int) -> bool:
    """Return ``True`` when the family is a matroid that equals its positroid envelope."""
    family = frozenset(tuple(sorted(B)) for B in bases)
    return is_matroid(family) and positroid_envelope(family, n) == family
