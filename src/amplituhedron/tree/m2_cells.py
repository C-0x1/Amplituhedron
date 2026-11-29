r"""Cells of the "kermit" triangulation of the :math:`m = 2` amplituhedron.

A cell is labelled by :math:`2 \le i_1 < \dots < i_k \le n - 1`; row :math:`r` of its matrices is

.. math:: (-1)^{r-1} e_1 + x_r\, e_{i_r} + y_r\, e_{i_r + 1}, \qquad x_r, y_r > 0 .

Row :math:`r` of :math:`Y = C Z` then spans the intersection of :math:`Y` with the plane of
:math:`Z_1, Z_{i_r}, Z_{i_r+1}`, which is how the coordinates are recovered from :math:`Y`.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.types import ExactMatrix, Subset, to_exact, to_fraction
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.from_matrix import affine_from_matrix
from amplituhedron.tree.brackets import bracket

__all__ = ["in_kermit_cell", "kermit_affine", "kermit_cells", "kermit_coordinates", "kermit_matrix"]


def kermit_cells(n: int, k: int) -> list[Subset]:
    """All index sets ``2 <= i_1 < ... < i_k <= n - 1``.

    References
    ----------
    [ArkaniHamedThomasTrnka2018], [BaoHe2019]

    Examples
    --------
    >>> len(kermit_cells(6, 2))
    6
    """
    return list(combinations(range(2, n), k))


def _check_cell(cell: Sequence[int], n: int) -> tuple[int, ...]:
    out = tuple(cell)
    if list(out) != sorted(set(out)) or (out and not (out[0] >= 2 and out[-1] <= n - 1)):
        raise ValidationError(f"{out} is not an increasing sequence in 2..{n - 1}")
    return out


def kermit_matrix(cell: Sequence[int], n: int, xs: Sequence[Any], ys: Sequence[Any]) -> ExactMatrix:
    """The matrix of the cell with the given coordinates (one ``x`` and one ``y`` per row)."""
    labels = _check_cell(cell, n)
    if len(xs) != len(labels) or len(ys) != len(labels):
        raise ValidationError(f"expected {len(labels)} values of x and of y")
    rows = []
    for r, i in enumerate(labels):
        row = [Fraction(0)] * n
        row[0] = Fraction((-1) ** r)
        row[i - 1] += to_fraction(xs[r])
        row[i] += to_fraction(ys[r])
        rows.append(row)
    return rows


def kermit_affine(cell: Sequence[int], n: int) -> AffinePermutation:
    """The positroid cell containing the matrices of a kermit cell."""
    ones = [1] * len(tuple(cell))
    return affine_from_matrix(kermit_matrix(cell, n, ones, ones))


def kermit_coordinates(Y: Any, Z: Any, cell: Sequence[int]) -> tuple[list[Fraction], list[Fraction]]:
    r"""Recover ``(xs, ys)`` from ``Y``.

    With :math:`a = \langle Y\, i\, i{+}1 \rangle`, :math:`b = \langle Y\, i{+}1\, 1 \rangle` and
    :math:`c = \langle Y\, 1\, i \rangle` for :math:`i = i_r`, the coordinates are
    :math:`x_r = (-1)^{r-1} b / a` and :math:`y_r = (-1)^{r-1} c / a`.

    Raises
    ------
    DegeneracyError
        If some :math:`\langle Y\, i_r\, i_r{+}1 \rangle` vanishes.
    """
    A, B = to_exact(Y), to_exact(Z)
    xs, ys = [], []
    for r, i in enumerate(_check_cell(cell, len(B))):
        a = bracket(A, B, (i, i + 1))
        if a == 0:
            raise DegeneracyError(f"<Y {i} {i + 1}> vanishes; the coordinates are not defined")
        sign = (-1) ** r
        xs.append(sign * bracket(A, B, (i + 1, 1)) / a)
        ys.append(sign * bracket(A, B, (1, i)) / a)
    return xs, ys


def in_kermit_cell(Y: Any, Z: Any, cell: Sequence[int]) -> bool:
    """Return ``True`` when ``Y`` is the image of a point of the cell (all coordinates positive)."""
    try:
        xs, ys = kermit_coordinates(Y, Z, cell)
    except DegeneracyError:
        return False
    return all(v > 0 for v in xs) and all(v > 0 for v in ys)
