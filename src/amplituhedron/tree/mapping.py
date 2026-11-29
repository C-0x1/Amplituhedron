r"""The amplituhedron map :math:`Y = C Z`.

For a totally non-negative :math:`C \in \mathrm{Gr}_{\ge 0}(k, n)` and positive external data
:math:`Z` the product :math:`Y = C Z` has rank :math:`k`; the amplituhedron
:math:`\mathcal{A}_{n,k,m}(Z)` is the set of all such points of :math:`\mathrm{Gr}(k, k+m)`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from amplituhedron.core.errors import DegeneracyError, DimensionError, PositivityError
from amplituhedron.core.exact_linalg import det, inverse, matmul, rank
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import ExactMatrix, to_exact
from amplituhedron.grassmannian.matrices import same_point
from amplituhedron.grassmannian.positivity import is_totally_nonnegative
from amplituhedron.tree.external_data import is_positive_data

__all__ = [
    "amplituhedron_map",
    "chart_coordinates",
    "chart_of",
    "image_point",
    "map_many",
    "map_symbolic",
    "same_image",
]
__features__ = ("C2",)


def amplituhedron_map(C: Any, Z: Any) -> ExactMatrix:
    """The exact product ``Y = C Z`` of a ``k x n`` and an ``n x (k + m)`` matrix.

    Examples
    --------
    >>> Z = [[1, t, t**2, t**3] for t in range(5)]
    >>> Y = amplituhedron_map([[1, 0, -1, -2, -3], [0, 1, 2, 3, 4]], Z)
    >>> [[int(x) for x in row] for row in Y]
    [[-5, -20, -70, -254], [10, 30, 100, 354]]
    """
    A, B = to_exact(C), to_exact(Z)
    if len(A[0]) != len(B):
        raise DimensionError(f"C has {len(A[0])} column(s) but Z has {len(B)} row(s)")
    return matmul(A, B)


def image_point(C: Any, Z: Any, check: bool = True) -> Result[ExactMatrix]:
    """The point ``Y = C Z`` of the amplituhedron with its provenance.

    With ``check=True`` the hypotheses are verified exactly: ``C`` is totally non-negative of full
    rank and ``Z`` is positive.  Under these hypotheses ``Y`` has rank ``k``.

    Raises
    ------
    PositivityError
        If a hypothesis fails.

    References
    ----------
    [ArkaniHamedTrnka2014]
    """
    A, B = to_exact(C), to_exact(Z)
    Y = amplituhedron_map(A, B)
    if not check:
        note = ("positivity of C and Z was not checked",)
        return Result(Y, Provenance(Status.EXACT, "Y = C Z", assumptions=note))
    if rank(A) < len(A) or not is_totally_nonnegative(A):
        raise PositivityError("C is not a totally non-negative matrix of full rank")
    if not is_positive_data(B):
        raise PositivityError("Z does not have positive ordered maximal minors")
    if rank(Y) < len(A):  # pragma: no cover - excluded by the theorem
        raise DegeneracyError("Y = C Z does not have full rank")
    provenance = Provenance(
        Status.THEOREM,
        "Y = C Z",
        assumptions=("C is totally non-negative of rank k", "Z has positive ordered maximal minors"),
        references=("ArkaniHamedTrnka2014",),
    )
    return Result(Y, provenance)


def map_symbolic(C: Any, Z: Any) -> Any:
    """The product ``C Z`` as a sympy matrix; either factor may contain symbols."""
    import sympy

    def sym(M: Any) -> Any:
        if isinstance(M, sympy.MatrixBase):
            return M
        return sympy.Matrix([[sympy.sympify(x) for x in row] for row in M])

    return (sym(C) * sym(Z)).applyfunc(sympy.expand)


def chart_of(Y: Any) -> ExactMatrix:
    """The representative ``[Id_k | y]`` of the row space of ``Y``.

    Raises
    ------
    DegeneracyError
        If the first ``k`` columns of ``Y`` are dependent, so the point is outside this chart.
    """
    A = to_exact(Y)
    k = len(A)
    left = [row[:k] for row in A]
    if len(A[0]) < k or det(left) == 0:
        raise DegeneracyError("the first k columns of Y are dependent; the point is outside the chart")
    return matmul(inverse(left), A)


def chart_coordinates(Y: Any) -> ExactMatrix:
    """The ``k x m`` block ``y`` of the representative ``[Id_k | y]``."""
    k = len(to_exact(Y))
    return [row[k:] for row in chart_of(Y)]


def same_image(Y1: Any, Y2: Any) -> bool:
    """Return ``True`` when two matrices represent the same point of ``Gr(k, k + m)``."""
    return same_point(Y1, Y2)


def map_many(samples: Iterable[Any], Z: Any) -> list[ExactMatrix]:
    """Images of many matrices (or sampled points carrying a ``matrix`` attribute)."""
    B = to_exact(Z)
    return [amplituhedron_map(getattr(s, "matrix", s), B) for s in samples]
