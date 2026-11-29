"""Independent computations of the dimension of a positroid cell."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from amplituhedron.core.rng import make_rng, random_positive_fraction
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.grassmannian.dimension import jacobian_rank
from amplituhedron.positroids.affine import as_affine
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.le_diagram import LeDiagram
from amplituhedron.positroids.le_network import le_boxes, le_matrix_generic, le_of_affine

__all__ = [
    "cross_check_dimension",
    "dimension_by_jacobian",
    "dimension_by_le",
    "dimension_by_length",
    "dimension_by_rank_conditions",
    "dimension_table",
]
__features__ = ("R13", "R37")


def dimension_by_length(f: Any) -> int:
    """``k (n - k)`` minus the number of inversions of the affine permutation."""
    return as_affine(f).dimension()


def dimension_by_le(f: Any) -> int:
    """Number of ones in the Le-diagram of the cell."""
    return le_of_affine(f).dimension


def dimension_by_jacobian(f: Any, seed: int = 0) -> int:
    """Exact rank of the Jacobian of the Le-network parameterisation at a random positive point."""
    diagram: LeDiagram = le_of_affine(f)
    boxes = le_boxes(diagram)
    if not boxes:
        return 0
    rng = make_rng(seed)
    point = [random_positive_fraction(rng) for _ in boxes]

    def param(values: Sequence[Any]) -> list[list[Any]]:
        return le_matrix_generic(diagram, dict(zip(boxes, values)))

    return jacobian_rank(param, point, diagram.pivots)


def dimension_by_rank_conditions(f: Any) -> int:
    r"""Count the codimension chord by chord.

    The codimension is the number of pairs of arcs :math:`a \to f(a)` and :math:`b \to f(b)` with
    :math:`a < b < f(b) < f(a)` (one arc nested in another, counted over one period), which is a
    reformulation of the inversion count.
    """
    g = as_affine(f)
    n = g.n
    nested = sum(1 for a in range(1, n + 1) for b in range(a + 1, a + n) if g(b) < g(a))
    return g.k * (n - g.k) - nested


def cross_check_dimension(f: Any) -> Result[dict[str, Any]]:
    """Run every method and report whether they agree (status: exact)."""
    values = {
        "length": dimension_by_length(f),
        "le_diagram": dimension_by_le(f),
        "jacobian": dimension_by_jacobian(f),
        "rank_conditions": dimension_by_rank_conditions(f),
    }
    report = {**values, "agree": len(set(values.values())) == 1}
    return Result(
        report,
        Provenance(Status.EXACT, "four dimension algorithms", (), ("KnutsonLamSpeyer2013", "Postnikov2006")),
    )


def dimension_table(k: int, n: int) -> list[dict[str, Any]]:
    """The cross-check report of every cell of ``Gr>=0(k, n)``."""
    return [{"cell": f.values, **cross_check_dimension(f).value} for f in enumerate_cells(k, n)]
