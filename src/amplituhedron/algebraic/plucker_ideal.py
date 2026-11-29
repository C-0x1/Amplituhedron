r"""The Plücker ideal of :math:`\mathrm{Gr}(k, n)` as explicit polynomials.

The coordinate :math:`p_I` of a sorted :math:`k`-subset :math:`I` is the symbol ``p_i1_..._ik``; for
labels in another order the sign of the sorting permutation is applied, and repeated labels give
zero.  The quadratic relations are

.. math:: \sum_{t=0}^{k} (-1)^t\, p_{i_1 \dots i_{k-1} j_t}\, p_{j_0 \dots \widehat{j_t} \dots j_k} = 0 .
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from itertools import combinations
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import Subset

__all__ = [
    "extended_symbol",
    "ideal_contains_point",
    "plucker_polynomials",
    "plucker_symbols",
    "three_term_polynomials",
]


def _check(k: int, n: int) -> None:
    if not 0 < k < n:
        raise ValidationError(f"need 0 < k < n, got k={k}, n={n}")


def plucker_symbols(k: int, n: int) -> dict[Subset, Any]:
    """The symbols ``p_I`` keyed by sorted ``k``-subsets of ``1..n``.

    Examples
    --------
    >>> plucker_symbols(2, 3)
    {(1, 2): p_1_2, (1, 3): p_1_3, (2, 3): p_2_3}
    """
    _check(k, n)
    return {I: sympy.Symbol("p_" + "_".join(str(a) for a in I)) for I in combinations(range(1, n + 1), k)}


def extended_symbol(labels: Sequence[int]) -> Any:
    """The antisymmetric extension: sign of the sorting permutation times the symbol, or zero."""
    items = list(labels)
    if len(set(items)) != len(items):
        return sympy.Integer(0)
    inversions = sum(1 for i in range(len(items)) for j in range(i + 1, len(items)) if items[i] > items[j])
    return (-1) ** inversions * sympy.Symbol("p_" + "_".join(str(a) for a in sorted(items)))


def _unique(polys: Iterable[Any]) -> list[Any]:
    seen: dict[Any, Any] = {}
    for poly in polys:
        e = sympy.expand(poly)
        if e == 0:
            continue
        canonical = -e if e.could_extract_minus_sign() else e
        seen.setdefault(canonical, canonical)
    return sorted(seen, key=str)


@cache
def _three_term(k: int, n: int) -> tuple[Any, ...]:
    out = []
    labels = range(1, n + 1)
    for S in combinations(labels, k - 2):
        rest = [x for x in labels if x not in S]
        for a, b, c, d in combinations(rest, 4):
            p = extended_symbol
            out.append(
                p((*S, a, b)) * p((*S, c, d)) - p((*S, a, c)) * p((*S, b, d)) + p((*S, a, d)) * p((*S, b, c))
            )
    return tuple(_unique(out))


def three_term_polynomials(k: int, n: int) -> list[Any]:
    r"""The three-term relations :math:`p_{Sab} p_{Scd} - p_{Sac} p_{Sbd} + p_{Sad} p_{Sbc}`.

    Examples
    --------
    >>> three_term_polynomials(2, 4)
    [p_1_2*p_3_4 - p_1_3*p_2_4 + p_1_4*p_2_3]
    """
    _check(k, n)
    if k < 2:
        return []
    return list(_three_term(k, n))


@cache
def _quadrics(k: int, n: int) -> tuple[Any, ...]:
    labels = range(1, n + 1)
    out = []
    for I in combinations(labels, k - 1):
        for J in combinations(labels, k + 1):
            total = sympy.Integer(0)
            for t in range(k + 1):
                total += (-1) ** t * extended_symbol((*I, J[t])) * extended_symbol(J[:t] + J[t + 1 :])
            out.append(total)
    return tuple(_unique(out))


def plucker_polynomials(k: int, n: int) -> list[Any]:
    """All quadratic Plücker relations (duplicates and signs removed), which generate the ideal."""
    _check(k, n)
    return list(_quadrics(k, n))


def ideal_contains_point(polys: Iterable[Any], p: Mapping[Subset, Any]) -> bool:
    """Check that every polynomial vanishes at the Plücker vector ``p`` (keys are sorted subsets)."""
    rules = {extended_symbol(I): sympy.sympify(v) for I, v in p.items()}
    for poly in polys:
        value = sympy.sympify(poly).subs(rules)
        if value.free_symbols:
            raise ValidationError(
                f"the point does not assign a value to {sorted(value.free_symbols, key=str)}"
            )
        if value != 0:
            return False
    return True
