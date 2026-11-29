r"""Bridge (BCFW) decompositions of positroid cells.

A cell of dimension :math:`d` is built from a zero-dimensional cell by :math:`d` bridges; each
bridge :math:`(a, c)` adds a positive multiple of column :math:`a` to column :math:`c`.  The
multipliers are positive coordinates on the cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import ExactMatrix, to_fraction
from amplituhedron.positroids.affine import AffinePermutation, as_affine

__all__ = [
    "BridgeDecomposition",
    "bridge_decomposition",
    "bridge_matrix",
    "bridge_matrix_generic",
    "bridge_matrix_symbolic",
]


@dataclass(frozen=True)
class BridgeDecomposition:
    """Result of decomposing a cell into bridges.

    Parameters
    ----------
    bridges
        The transpositions ``(a, c)`` in the order they are found.
    states
        The window values after each swap.
    base
        The zero-dimensional cell reached at the end.
    """

    bridges: tuple[tuple[int, int], ...]
    states: tuple[tuple[int, ...], ...]
    base: AffinePermutation


def bridge_decomposition(f: Any) -> BridgeDecomposition:
    """Decompose a cell into bridges.

    Repeatedly take the smallest position ``a`` that is not a fixed point and the next non-fixed
    position ``c > a``; if ``f(a) < f(c)`` swap the two values, otherwise move on to the next ``a``.

    References
    ----------
    [ArkaniHamedEtAl2016]

    Examples
    --------
    >>> bridge_decomposition((3, 4, 5, 6)).bridges
    ((1, 2), (2, 3), (1, 2), (2, 4))
    """
    cell = as_affine(f)
    n, g = cell.n, list(cell.values)

    def fixed(i: int) -> bool:
        return g[i - 1] in (i, i + n)

    bridges: list[tuple[int, int]] = []
    states: list[tuple[int, ...]] = []
    while not all(fixed(i) for i in range(1, n + 1)):
        for a in range(1, n + 1):
            if fixed(a):
                continue
            c = next((x for x in range(a + 1, n + 1) if not fixed(x)), None)
            if c is not None and g[a - 1] < g[c - 1]:
                g[a - 1], g[c - 1] = g[c - 1], g[a - 1]
                bridges.append((a, c))
                states.append(tuple(g))
                break
        else:  # pragma: no cover - cannot happen for a valid bounded affine permutation
            raise ValidationError("no bridge found")
    return BridgeDecomposition(tuple(bridges), tuple(states), AffinePermutation(tuple(g)))


def bridge_matrix_generic(f: Any, alphas: Sequence[Any]) -> list[list[Any]]:
    """Matrix of the cell for bridge coordinates from any ring (numbers or sympy symbols).

    Starting from the unit rows of the coloops of the base cell, the bridges are applied in
    reverse order: column ``c`` receives ``(-1)^q * alpha * column a``, where ``q`` is the number
    of coloops strictly between ``a`` and ``c`` in the state after that swap.
    """
    cell = as_affine(f)
    n = cell.n
    dec = bridge_decomposition(cell)
    if len(alphas) != len(dec.bridges):
        raise ValidationError(f"expected {len(dec.bridges)} bridge coordinates, got {len(alphas)}")
    rows = dec.base.coloops()
    C: list[list[Any]] = [[1 if j == r else 0 for j in range(1, n + 1)] for r in rows]
    for m in range(len(dec.bridges) - 1, -1, -1):
        a, c = dec.bridges[m]
        state = dec.states[m]
        q = sum(1 for b in range(a + 1, c) if state[b - 1] == b + n)
        for row in C:
            row[c - 1] = row[c - 1] + (-1) ** q * alphas[m] * row[a - 1]
    return C


def bridge_matrix(f: Any, alphas: Sequence[Any] | None = None) -> ExactMatrix:
    """Exact matrix of the cell for positive bridge coordinates (all equal to 1 by default)."""
    count = len(bridge_decomposition(f).bridges)
    values = [Fraction(1)] * count if alphas is None else [to_fraction(a) for a in alphas]
    return [[Fraction(x) for x in row] for row in bridge_matrix_generic(f, values)]


def bridge_matrix_symbolic(f: Any) -> Any:
    """Sympy matrix of the cell in symbols ``alpha_1, ..., alpha_d``."""
    import sympy

    count = len(bridge_decomposition(f).bridges)
    return sympy.Matrix(
        bridge_matrix_generic(f, [sympy.Symbol(f"alpha_{m + 1}", positive=True) for m in range(count)])
    )
