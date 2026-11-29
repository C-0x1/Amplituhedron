"""Enumeration of the positroid cells of the totally non-negative Grassmannian."""

from __future__ import annotations

from functools import cache
from itertools import permutations, product
from math import factorial

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation

__all__ = [
    "cells_of_dimension",
    "count_all_cells",
    "count_cells",
    "enumerate_cells",
    "euler_characteristic",
    "f_vector",
]
__features__ = ("R09",)


@cache
def _cells(k: int, n: int) -> tuple[AffinePermutation, ...]:
    found = set()
    for pi in permutations(range(1, n + 1)):
        fixed = [i for i in range(n) if pi[i] == i + 1]
        base = [pi[i] if pi[i] > i + 1 else pi[i] + n for i in range(n)]
        moved = sum(base[i] - (i + 1) for i in range(n) if i not in fixed)
        need, rem = divmod(k * n - moved, n)
        if rem or not 0 <= need <= len(fixed):
            continue
        for choice in product((0, 1), repeat=len(fixed)):
            if sum(choice) != need:
                continue
            values = list(base)
            for idx, c in zip(fixed, choice):
                values[idx] = idx + 1 + (n if c else 0)
            found.add(AffinePermutation(tuple(values)))
    return tuple(sorted(found, key=lambda f: (-f.dimension(), f.values)))


def enumerate_cells(k: int, n: int) -> list[AffinePermutation]:
    """All cells of ``Gr>=0(k, n)``, by decreasing dimension and then by window values.

    Raises
    ------
    ValidationError
        If the enumeration would exceed the configured ``max_cells`` safety limit.

    References
    ----------
    [Postnikov2006], [Williams2005]

    Examples
    --------
    >>> len(enumerate_cells(2, 4)), enumerate_cells(2, 4)[0].values
    (33, (3, 4, 5, 6))
    """
    if not 0 <= k <= n or n < 1:
        raise ValidationError(f"need 0 <= k <= n and n >= 1, got k={k}, n={n}")
    if factorial(n) > get_config().max_cells:
        raise ValidationError(f"enumeration for n={n} exceeds the configured max_cells limit")
    return list(_cells(k, n))


def count_cells(k: int, n: int) -> int:
    """Number of cells of ``Gr>=0(k, n)``."""
    return len(enumerate_cells(k, n))


def f_vector(k: int, n: int) -> list[int]:
    """Number of cells of dimension ``0, 1, ..., k (n - k)``.

    Examples
    --------
    >>> f_vector(2, 4)
    [6, 12, 10, 4, 1]
    """
    counts = [0] * (k * (n - k) + 1)
    for f in enumerate_cells(k, n):
        counts[f.dimension()] += 1
    return counts


def euler_characteristic(k: int, n: int) -> int:
    """Alternating sum of the f-vector (equal to 1: the space is a closed ball).

    References
    ----------
    [GalashinKarpLam2022]
    """
    return sum((-1) ** d * c for d, c in enumerate(f_vector(k, n)))


def cells_of_dimension(k: int, n: int, d: int) -> list[AffinePermutation]:
    """The cells of a given dimension."""
    return [f for f in enumerate_cells(k, n) if f.dimension() == d]


def count_all_cells(n: int) -> int:
    """Total number of cells over all ranks ``k = 0..n``."""
    return sum(count_cells(k, n) for k in range(n + 1))
