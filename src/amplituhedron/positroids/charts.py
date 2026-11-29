"""Positive coordinate charts on positroid cells (bridge and Le-network coordinates)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng, random_positive_fraction
from amplituhedron.core.types import ExactMatrix
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.bridges import bridge_matrix, bridge_matrix_symbolic
from amplituhedron.positroids.le_network import le_boxes, le_matrix, le_matrix_symbolic, le_of_affine

__all__ = ["CellChart", "chart"]
__features__ = ("R04",)


@dataclass(frozen=True)
class CellChart:
    """A bijection from positive parameters to the points of a cell.

    Parameters
    ----------
    cell
        The positroid cell.
    kind
        ``"bridge"`` or ``"le"``.
    """

    cell: AffinePermutation
    kind: str = "bridge"

    def __post_init__(self) -> None:
        if self.kind not in ("bridge", "le"):
            raise ValidationError(f"unknown chart kind {self.kind!r}")

    @property
    def dimension(self) -> int:
        """Number of parameters (the dimension of the cell)."""
        return self.cell.dimension()

    def matrix(self, params: Sequence[Any]) -> ExactMatrix:
        """The point of the cell with the given positive parameters."""
        if len(params) != self.dimension:
            raise ValidationError(f"expected {self.dimension} parameters, got {len(params)}")
        if self.kind == "bridge":
            return bridge_matrix(self.cell, params)
        diagram = le_of_affine(self.cell)
        return le_matrix(diagram, dict(zip(le_boxes(diagram), params)))

    def symbolic(self) -> Any:
        """The parameterisation as a sympy matrix."""
        return (
            bridge_matrix_symbolic(self.cell)
            if self.kind == "bridge"
            else le_matrix_symbolic(le_of_affine(self.cell))
        )

    def sample(self, seed: int | None = None) -> ExactMatrix:
        """A reproducible random point of the cell with positive rational parameters."""
        rng = make_rng(seed)
        return self.matrix([random_positive_fraction(rng) for _ in range(self.dimension)])

    def dlog_form_latex(self) -> str:
        """LaTeX of the canonical form of the cell in these coordinates."""
        if self.dimension == 0:
            return "1"
        name = "\\alpha" if self.kind == "bridge" else "w"
        return " \\wedge ".join(
            f"\\frac{{d{name}_{{{m}}}}}{{{name}_{{{m}}}}}" for m in range(1, self.dimension + 1)
        )


def chart(f: Any, kind: str = "bridge") -> CellChart:
    """The chart of the given kind on a cell.

    Examples
    --------
    >>> chart((2, 5, 4, 7)).dimension
    2
    """
    return CellChart(as_affine(f), kind)
