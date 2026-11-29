r"""Positive external data :math:`Z` of an amplituhedron.

The external data of :math:`\mathcal{A}_{n,k,m}` is an :math:`n \times (k+m)` matrix with rows
:math:`Z_1, \dots, Z_n` whose ordered maximal minors
:math:`\langle i_1 \dots i_{k+m} \rangle`, :math:`i_1 < \dots < i_{k+m}`, are all positive.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

from amplituhedron.core.errors import DimensionError, PositivityError, ValidationError
from amplituhedron.core.exact_linalg import det, rank
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import ExactMatrix, to_exact, to_fraction, transpose

__all__ = [
    "data_report",
    "is_positive_data",
    "moment_curve_data",
    "ordered_minors",
    "random_positive_data",
    "standard_data",
    "twisted_shift",
    "validate_data",
]
__features__ = ("C2",)


def moment_curve_data(ts: Sequence[Any], d: int) -> ExactMatrix:
    r"""Rows :math:`(1, t, \dots, t^{d-1})` for the given parameters.

    For strictly increasing parameters every ordered maximal minor is a positive Vandermonde
    determinant, so the matrix is positive external data.

    Examples
    --------
    >>> [[int(x) for x in row] for row in moment_curve_data([0, 1, 2], 3)]
    [[1, 0, 0], [1, 1, 1], [1, 2, 4]]
    """
    if d < 1:
        raise ValidationError(f"need d >= 1, got {d}")
    return [[to_fraction(t) ** e for e in range(d)] for t in ts]


def ordered_minors(Z: Any) -> dict[tuple[int, ...], Fraction]:
    """All ordered maximal minors of the rows of ``Z``, keyed by the sorted row labels."""
    A = to_exact(Z)
    n, d = len(A), len(A[0])
    return {tuple(i + 1 for i in I): det([A[i] for i in I]) for I in combinations(range(n), d)}


def is_positive_data(Z: Any) -> bool:
    """Return ``True`` when ``Z`` has at least as many rows as columns and positive ordered maximal minors."""
    A = to_exact(Z)
    return len(A) >= len(A[0]) and all(v > 0 for v in ordered_minors(A).values())


def validate_data(Z: Any, params: AmplituhedronParams) -> ExactMatrix:
    """Return ``Z`` as an exact matrix after checking its shape and positivity.

    Raises
    ------
    DimensionError
        If the shape is not ``n x (k + m)``.
    PositivityError
        If an ordered maximal minor is not positive.
    """
    A = to_exact(Z)
    if (len(A), len(A[0])) != (params.n, params.ambient_dim):
        expected = f"{params.n} x {params.ambient_dim}"
        raise DimensionError(f"expected a {expected} matrix, got {len(A)} x {len(A[0])}")
    bad = [I for I, v in ordered_minors(A).items() if v <= 0]
    if bad:
        raise PositivityError(f"{len(bad)} ordered maximal minor(s) are not positive, e.g. rows {bad[0]}")
    return A


def random_positive_data(n: int, d: int, seed: int | None = None, method: str = "cauchy") -> ExactMatrix:
    """Reproducible random positive data with ``n`` rows and ``d`` columns.

    For ``d < n`` this is the transpose of a sampled totally positive point of ``Gr(d, n)``; for
    ``d == n`` it is a totally positive square matrix.
    """
    from amplituhedron.grassmannian.sampling import sample_positive
    from amplituhedron.grassmannian.tp_matrices import random_tp_matrix

    if not 1 <= d <= n:
        raise ValidationError(f"need 1 <= d <= n, got n={n}, d={d}")
    if d == n:
        return random_tp_matrix(n, n, make_rng(seed))
    return transpose(sample_positive(d, n, method, seed).matrix)


def twisted_shift(Z: Any, k: int) -> ExactMatrix:
    r"""The twisted cyclic shift :math:`(Z_2, \dots, Z_n, (-1)^{k-1} Z_1)`.

    The shifted matrix is again positive exactly when :math:`m` is even, which is the cyclic
    symmetry of the amplituhedron for even :math:`m`.
    """
    A = to_exact(Z)
    return [*A[1:], [(-1) ** (k - 1) * x for x in A[0]]]


def standard_data(params: AmplituhedronParams) -> ExactMatrix:
    """The moment curve at ``t = 1, ..., n`` with ``k + m`` columns."""
    return moment_curve_data(range(1, params.n + 1), params.ambient_dim)


def data_report(Z: Any) -> Result[dict[str, Any]]:
    """Shape, exact rank, positivity and the extreme ordered maximal minors of ``Z``."""
    A = to_exact(Z)
    values = list(ordered_minors(A).values())
    report = {
        "n": len(A),
        "d": len(A[0]),
        "rank": rank(A),
        "positive": bool(values) and all(v > 0 for v in values),
        "num_minors": len(values),
        "min_minor": min(values) if values else None,
        "max_minor": max(values) if values else None,
    }
    return Result(report, Provenance(Status.EXACT, "ordered maximal minors over the rationals"))
