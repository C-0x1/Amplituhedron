r"""Positroid varieties as zero sets of explicit equations.

The positroid variety of a cell is cut out, inside the Grassmannian, by the vanishing of the
Plücker coordinates that are not bases of its positroid.  Its dimension can therefore be read off
from the rank of the Jacobian of these equations at a generic point of the cell.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.algebraic.numerical_ag import local_dimension
from amplituhedron.algebraic.plucker_ideal import plucker_polynomials, plucker_symbols
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.positroids.affine import as_affine
from amplituhedron.positroids.charts import CellChart
from amplituhedron.positroids.oh import bases_of_cell

__all__ = ["dimension_agrees", "positroid_equations", "variety_dimension_at"]


def positroid_equations(f: Any) -> list[Any]:
    """The Plücker relations together with the coordinates ``p_I`` of all non-bases ``I``.

    References
    ----------
    [KnutsonLamSpeyer2013]
    """
    cell = as_affine(f)
    symbols = plucker_symbols(cell.k, cell.n)
    bases = bases_of_cell(cell)
    return plucker_polynomials(cell.k, cell.n) + [symbols[I] for I in symbols if I not in bases]


def variety_dimension_at(f: Any, seed: int = 0) -> int:
    """Dimension of the positroid variety at a seeded random point of the cell (exact Jacobian rank).

    The tangent-space dimension of the affine cone is computed at the Plücker vector of the
    point, and one is subtracted for the projectivisation.
    """
    cell = as_affine(f)
    symbols = plucker_symbols(cell.k, cell.n)
    minors = maximal_minors(CellChart(cell).sample(seed))
    gens = [symbols[I] for I in symbols]
    return local_dimension(positroid_equations(cell), gens, [minors[I] for I in symbols]) - 1


def dimension_agrees(f: Any, seed: int = 0) -> bool:
    """Check that the dimension from the equations equals the combinatorial dimension of the cell."""
    return variety_dimension_at(f, seed) == as_affine(f).dimension()
