"""Symmetries acting on positroid cells: cyclic shift, duality and reflection."""

from __future__ import annotations

from typing import Any

from amplituhedron.positroids.affine import AffinePermutation, as_affine

__all__ = ["dual_cell", "reflect_cell", "shift_cell"]


def shift_cell(f: Any, s: int = 1) -> AffinePermutation:
    """Cell of the cyclically shifted matrix: ``f'(i) = f(i + s) - s``.

    Examples
    --------
    >>> shift_cell((2, 5, 4, 7)).values
    (4, 3, 6, 5)
    """
    g = as_affine(f)
    return AffinePermutation(tuple(g(i + s) - s for i in range(1, g.n + 1)))


def dual_cell(f: Any) -> AffinePermutation:
    """Cell of the dual point: ``f*(i) = g(i) + n`` with ``g`` the inverse of the periodic extension."""
    g = as_affine(f)
    return AffinePermutation(tuple(v + g.n for v in g.inverse()))


def reflect_cell(f: Any) -> AffinePermutation:
    """Cell of the reflected matrix (column order reversed).

    ``f'(i) = n + 1 - g(n + 1 - i)`` moved by multiples of ``n`` into ``[i, i + n]``; loops stay
    loops and coloops stay coloops.
    """
    cell = as_affine(f)
    n, g = cell.n, cell.inverse()
    values = []
    for i in range(1, n + 1):
        j = n + 1 - i
        if g[j - 1] == j:
            values.append(i)
        elif g[j - 1] == j - n:
            values.append(i + n)
        else:
            v = n + 1 - g[j - 1]
            while v < i:
                v += n
            while v > i + n:
                v -= n
            values.append(v)
    return AffinePermutation(tuple(values))
