r"""Duality :math:`\mathrm{Gr}(k, n) \to \mathrm{Gr}(n-k, n)` by orthogonal complements.

With the alternating column signs used here the map sends the totally non-negative
Grassmannian to the totally non-negative Grassmannian, and :math:`p_I` to a multiple of the
complementary coordinate.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.exact_linalg import nullspace
from amplituhedron.core.subsets import complement
from amplituhedron.core.types import ExactMatrix, Subset
from amplituhedron.grassmannian.matrices import as_point

__all__ = ["dual_minor_map", "dual_point", "orthogonal_complement"]


def orthogonal_complement(C: Any) -> ExactMatrix:
    """An ``(n-k) x n`` matrix whose rows span the orthogonal complement of the row space."""
    basis = nullspace(as_point(C))
    if not basis:
        raise DegeneracyError("the orthogonal complement of the full space is trivial (k = n)")
    return basis


def dual_point(C: Any) -> ExactMatrix:
    r"""The orthogonal complement with column :math:`j` multiplied by :math:`(-1)^j`."""
    return [[(-1) ** j * x for j, x in enumerate(row, 1)] for row in orthogonal_complement(C)]


def dual_minor_map(I: Any, n: int) -> Subset:
    """The complementary subset labelling the corresponding coordinate of the dual point."""
    return complement(I, n)
