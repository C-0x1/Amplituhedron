"""Equivalence of cells under symmetries and across different encodings."""

from __future__ import annotations

from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.from_matrix import affine_from_matrix
from amplituhedron.positroids.le_diagram import LeDiagram
from amplituhedron.positroids.le_network import affine_of_le
from amplituhedron.positroids.necklace import affine_from_necklace
from amplituhedron.positroids.symmetry import dual_cell, reflect_cell, shift_cell

__all__ = ["are_equivalent", "canonical_representative", "orbit", "orbit_classes", "same_cell", "to_cell"]
__features__ = ("R15",)

GROUPS = ("cyclic", "dihedral", "dihedral+dual")


def to_cell(obj: Any) -> AffinePermutation:
    """Convert any supported encoding to a bounded affine permutation.

    Accepted: an :class:`AffinePermutation`, a tuple of window values, a necklace (tuple of
    tuples), a :class:`LeDiagram`, or a matrix (list of rows).
    """
    if isinstance(obj, AffinePermutation):
        return obj
    if isinstance(obj, LeDiagram):
        return affine_of_le(obj)
    if isinstance(obj, tuple) and obj and all(isinstance(x, tuple) for x in obj):
        return affine_from_necklace(obj)
    if isinstance(obj, tuple):
        return AffinePermutation(obj)
    if isinstance(obj, list):
        return affine_from_matrix(obj)
    raise ValidationError(f"cannot interpret {type(obj).__name__} as a positroid cell")


def orbit(f: Any, group: str = "cyclic") -> set[AffinePermutation]:
    """The orbit of a cell under the chosen symmetry group."""
    if group not in GROUPS:
        raise ValidationError(f"unknown group {group!r}; choose from {GROUPS}")
    cell = to_cell(f)
    out = {shift_cell(cell, s) for s in range(cell.n)}
    if group != "cyclic":
        out |= {reflect_cell(g) for g in out}
    if group == "dihedral+dual":
        out |= {dual_cell(g) for g in out}
    return out


def canonical_representative(f: Any, group: str = "cyclic") -> AffinePermutation:
    """The orbit element with the lexicographically smallest window values."""
    return min(orbit(f, group), key=lambda g: g.values)


def are_equivalent(f: Any, g: Any, group: str = "cyclic") -> bool:
    """Return ``True`` when the two cells lie in one orbit."""
    return to_cell(g) in orbit(f, group)


def orbit_classes(k: int, n: int, group: str = "cyclic") -> dict[AffinePermutation, list[AffinePermutation]]:
    """Partition the cells of ``Gr>=0(k, n)`` into orbits, keyed by canonical representative."""
    classes: dict[AffinePermutation, list[AffinePermutation]] = {}
    for f in enumerate_cells(k, n):
        classes.setdefault(canonical_representative(f, group), []).append(f)
    return classes


def same_cell(*representations: Any) -> bool:
    """Return ``True`` when all the given encodings describe one cell."""
    cells = {to_cell(r) for r in representations}
    return len(cells) == 1
