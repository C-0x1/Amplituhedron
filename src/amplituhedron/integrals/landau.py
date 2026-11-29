r"""Landau analysis of one-loop integrals.

For a one-loop polygon with internal masses :math:`m_i` and propagator momenta :math:`q_i` the
modified Cayley matrix is

.. math:: Y_{ij} = \tfrac12 \left( m_i^2 + m_j^2 - (q_i - q_j)^2 \right),

and the leading Landau singularity lies on :math:`\det Y = 0`.  A null vector of :math:`Y` gives the
Feynman parameters at the singularity; the singularity is on the physical sheet when they can be
chosen non-negative.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status

__all__ = [
    "alpha_solution",
    "bubble_thresholds",
    "cayley_matrix",
    "is_physical",
    "landau_report",
    "leading_landau_polynomial",
    "massless_box_singularities",
    "triangle_anomalous_threshold",
]


def cayley_matrix(masses2: Sequence[Any], invariants: Mapping[tuple[int, int], Any]) -> Any:
    """The modified Cayley matrix of a one-loop polygon.

    Parameters
    ----------
    masses2
        Squared internal masses, one per propagator.
    invariants
        ``(i, j) -> (q_i - q_j)^2`` for 1-based labels ``i < j``; missing pairs count as zero.

    References
    ----------
    [Landau1959]
    """
    m = [sympy.sympify(v) for v in masses2]
    n = len(m)
    if any(not (1 <= i < j <= n) for i, j in invariants):
        raise ValidationError(f"invariants are labelled by pairs 1 <= i < j <= {n}")

    def entry(i: int, j: int) -> Any:
        if i == j:
            return m[i]
        key = (min(i, j) + 1, max(i, j) + 1)
        return (m[i] + m[j] - sympy.sympify(invariants.get(key, 0))) / 2

    return sympy.Matrix(n, n, entry)


def leading_landau_polynomial(Y: Any) -> Any:
    """The determinant of the Cayley matrix, factored."""
    return sympy.factor(sympy.Matrix(Y).det())


def bubble_thresholds(m1: Any, m2: Any) -> set[Any]:
    r"""Values of :math:`s` at which the bubble is singular: :math:`(m_1 + m_2)^2` and :math:`(m_1 - m_2)^2`.

    Examples
    --------
    >>> bubble_thresholds(1, 2) == {1, 9}
    True
    """
    s = sympy.Symbol("s")
    a, b = sympy.sympify(m1), sympy.sympify(m2)
    Y = cayley_matrix([a**2, b**2], {(1, 2): s})
    return {sympy.simplify(root) for root in sympy.solve(Y.det(), s)}


def alpha_solution(Y: Any) -> list[Any]:
    """Feynman parameters at a singular point: the null vector of ``Y`` normalised to sum to one."""
    null = sympy.Matrix(Y).nullspace()
    if len(null) != 1:
        raise ValidationError(f"expected a one-dimensional null space, found dimension {len(null)}")
    vector = list(null[0])
    total = sum(vector)
    if total == 0:
        raise ValidationError("the null vector cannot be normalised to sum to one")
    return [sympy.simplify(v / total) for v in vector]


def is_physical(alphas: Sequence[Any]) -> bool:
    """Return ``True`` when all Feynman parameters are non-negative after normalisation."""
    total = sum(alphas)
    return all(bool(sympy.sympify(a / total) >= 0) for a in alphas)


def massless_box_singularities(s: Any = None, t: Any = None) -> Any:
    r"""The leading Landau polynomial :math:`(s t / 4)^2` of the massless box.

    It vanishes exactly when :math:`s t = 0`.

    References
    ----------
    [DennenSpradlinVolovich2016]
    """
    ss = sympy.Symbol("s") if s is None else sympy.sympify(s)
    tt = sympy.Symbol("t") if t is None else sympy.sympify(t)
    Y = cayley_matrix([0, 0, 0, 0], {(1, 3): ss, (2, 4): tt})
    return sympy.factor(Y.det())


def triangle_anomalous_threshold(m: Any = None, M: Any = None) -> list[Any]:
    r"""Singular values of :math:`s` for a triangle with equal internal masses.

    Two external legs have mass :math:`M`, the third has invariant :math:`s`, and all internal
    masses equal :math:`m`.  The non-trivial root :math:`s = 4 M^2 - M^4 / m^2` is the anomalous
    threshold.
    """
    mm = sympy.Symbol("m", positive=True) if m is None else sympy.sympify(m)
    MM = sympy.Symbol("M", positive=True) if M is None else sympy.sympify(M)
    s = sympy.Symbol("s")
    Y = cayley_matrix([mm**2] * 3, {(1, 2): MM**2, (1, 3): MM**2, (2, 3): s})
    return sorted((sympy.simplify(root) for root in sympy.solve(Y.det(), s)), key=str)


def landau_report(kind: str) -> Result[dict[str, Any]]:
    """Symbolic summary for ``kind`` in ``"bubble"``, ``"triangle"`` or ``"box"`` (exact)."""
    s, t = sympy.symbols("s t")
    m1, m2, m, M = sympy.symbols("m1 m2 m M", positive=True)
    if kind == "bubble":
        Y = cayley_matrix([m1**2, m2**2], {(1, 2): s})
        singular: Any = sorted(bubble_thresholds(m1, m2), key=str)
    elif kind == "triangle":
        Y = cayley_matrix([m**2] * 3, {(1, 2): M**2, (1, 3): M**2, (2, 3): s})
        singular = triangle_anomalous_threshold(m, M)
    elif kind == "box":
        Y = cayley_matrix([0, 0, 0, 0], {(1, 3): s, (2, 4): t})
        singular = [sympy.Eq(s * t, 0)]
    else:
        raise ValidationError(f"unknown kind {kind!r}; choose 'bubble', 'triangle' or 'box'")
    report = {
        "kind": kind,
        "cayley_matrix": Y,
        "polynomial": leading_landau_polynomial(Y),
        "singular": singular,
    }
    return Result(
        report, Provenance(Status.EXACT, "determinant of the Cayley matrix", references=("Landau1959",))
    )
