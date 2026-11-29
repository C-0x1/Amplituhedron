"""Dimension and degrees-of-freedom analysis of Grassmannians and their parameterisations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import comb
from typing import Any

from amplituhedron.core.types import to_fraction

__all__ = [
    "dimension_report",
    "grassmannian_dimension",
    "jacobian_rank",
    "num_three_term_relations",
    "plucker_embedding_dimension",
]
__features__ = ("R05",)


def grassmannian_dimension(k: int, n: int) -> int:
    """The dimension ``k (n - k)``.

    Examples
    --------
    >>> grassmannian_dimension(3, 6)
    9
    """
    return k * (n - k)


def plucker_embedding_dimension(k: int, n: int) -> int:
    """Dimension of the projective space of the Pluecker embedding."""
    return comb(n, k) - 1


def num_three_term_relations(k: int, n: int) -> int:
    """Number of three-term Pluecker relations.

    Examples
    --------
    >>> num_three_term_relations(2, 4), num_three_term_relations(3, 6)
    (1, 30)
    """
    return comb(n, k - 2) * comb(n - k + 2, 4) if k >= 2 else 0


def jacobian_rank(param: Callable[[Sequence[Any]], Any], point: Sequence[Any], chart: Sequence[int]) -> int:
    """Exact rank of the Jacobian of the chart coordinates of a parameterisation.

    Parameters
    ----------
    param
        Function from a list of parameters (it must accept sympy symbols) to a ``k x n`` matrix.
    point
        Rational parameter values at which the rank is evaluated.
    chart
        Subset whose chart is used to remove the ``GL(k)`` redundancy.

    Notes
    -----
    Status: exact (symbolic differentiation, exact substitution).
    """
    import sympy

    symbols = sympy.symbols(f"u0:{len(point)}")
    M = sympy.Matrix(param(list(symbols)))
    idx = [j - 1 for j in chart]
    reduced = M.extract(list(range(M.rows)), idx).inv() * M
    others = [j for j in range(M.cols) if j not in idx]
    coords = [reduced[r, j] for r in range(M.rows) for j in others]
    jac = sympy.Matrix(coords).jacobian(sympy.Matrix(symbols))
    values = {s: sympy.Rational(f.numerator, f.denominator) for s, f in zip(symbols, map(to_fraction, point))}
    return int(jac.subs(values).rank())


def dimension_report(k: int, n: int) -> dict[str, Any]:
    """Collect the dimension counts for ``Gr(k, n)`` and the amplituhedra it maps to."""
    return {
        "k": k,
        "n": n,
        "grassmannian_dimension": grassmannian_dimension(k, n),
        "plucker_embedding_dimension": plucker_embedding_dimension(k, n),
        "num_plucker": comb(n, k),
        "num_three_term_relations": num_three_term_relations(k, n),
        "amplituhedron_dimension": {m: k * m for m in (1, 2, 4) if n >= k + m},
    }
