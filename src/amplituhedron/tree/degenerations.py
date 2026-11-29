r"""Degenerations of external data and the vanishing orders of brackets along them.

A family is a function :math:`t \mapsto Z(t)`; the limits provided here stay positive for
:math:`0 < t \le 1` and reach a degenerate configuration at :math:`t = 0`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.exact_linalg import matmul
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import ExactMatrix, Subset, to_exact, to_fraction
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.external_data import is_positive_data
from amplituhedron.tree.facets import facet_labels

__all__ = ["collinear_limit", "degeneration_report", "soft_limit", "track_brackets", "vanishing_orders"]
__features__ = ("R22",)

Family = Callable[[Any], Any]


def collinear_limit(Z: Any, i: int, t: Any) -> ExactMatrix:
    r"""Replace :math:`Z_{i+1}` by :math:`Z_i + t (Z_{i+1} - Z_i)`.

    At :math:`t = 0` the two points coincide and :math:`t = 1` returns the data unchanged.
    """
    B = to_exact(Z)
    if not 1 <= i < len(B):
        raise ValidationError(f"need 1 <= i < n, got i = {i}")
    s = to_fraction(t)
    B[i] = [a + s * (b - a) for a, b in zip(B[i - 1], B[i])]
    return B


def soft_limit(Z: Any, i: int, t: Any, a: Any = 1, b: Any = 1) -> ExactMatrix:
    r"""Replace :math:`Z_i` by :math:`a Z_{i-1} + b Z_{i+1} + t Z_i` with :math:`a, b \ge 0`.

    At :math:`t = 0` the point lies on the line through its two neighbours.
    """
    B = to_exact(Z)
    if not 2 <= i <= len(B) - 1:
        raise ValidationError(f"need 2 <= i <= n - 1, got i = {i}")
    s, fa, fb = to_fraction(t), to_fraction(a), to_fraction(b)
    if fa < 0 or fb < 0:
        raise ValidationError("the coefficients a and b must be non-negative")
    B[i - 1] = [fa * x + fb * z + s * y for x, y, z in zip(B[i - 2], B[i - 1], B[i])]
    return B


def _labels(n: int, k: int, m: int) -> list[Subset]:
    return [(i,) for i in range(1, n + 1)] if m == 1 else facet_labels(n, k, m)


def track_brackets(family: Family, ts: Sequence[Any], C: Any, m: int) -> dict[Subset, list[Fraction]]:
    """Exact values of the facet brackets of ``Y = C Z(t)`` for each ``t`` (in the given order)."""
    A = to_exact(C)
    table: dict[Subset, list[Fraction]] = {}
    for t in ts:
        B = to_exact(family(t))
        Y = matmul(A, B)
        for labs in _labels(len(B), len(A), m):
            table.setdefault(labs, []).append(bracket(Y, B, labs))
    return table


def vanishing_orders(family: Family, ts: Sequence[Any], C: Any, m: int) -> dict[Subset, int | None]:
    """Vanishing order of each facet bracket as ``t -> 0``.

    The order is the rounded log-log slope between the two smallest positive values of ``t``;
    ``None`` marks a bracket that is zero at both.
    """
    small = sorted(to_fraction(t) for t in ts if to_fraction(t) > 0)[:2]
    if len(small) < 2:
        raise ValidationError("at least two distinct positive values of t are needed")
    t_low, t_high = small
    table = track_brackets(family, [t_high, t_low], C, m)
    orders: dict[Subset, int | None] = {}
    for labs, (high, low) in table.items():
        if high == 0 or low == 0:
            orders[labs] = None
        else:
            slope = math.log(abs(high) / abs(low)) / math.log(t_high / t_low)
            orders[labs] = round(slope)
    return orders


def degeneration_report(family: Family, ts: Sequence[Any], C: Any, m: int) -> Result[dict[str, Any]]:
    """Bracket table, vanishing orders and positivity of the data along a family (orders are numeric)."""
    orders = vanishing_orders(family, ts, C, m)
    report = {
        "ts": [to_fraction(t) for t in ts],
        "brackets": track_brackets(family, ts, C, m),
        "orders": orders,
        "vanishing": [labs for labs, order in orders.items() if order is None or order > 0],
        "positive_along_family": all(is_positive_data(family(t)) for t in ts if to_fraction(t) > 0),
    }
    provenance = Provenance(
        Status.NUMERIC,
        "log-log slopes of exactly evaluated brackets",
        assumptions=("the two smallest values of t are in the asymptotic regime",),
    )
    return Result(report, provenance)
