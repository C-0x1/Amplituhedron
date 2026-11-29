r"""R-invariants and NMHV tree amplitudes in bosonised momentum-twistor variables.

Here :math:`Z_i \in \mathbb{R}^5` and :math:`Y` is a single row (the :math:`k = 1`, :math:`m = 4`
amplituhedron).  The R-invariant is

.. math::

   [a\, b\, c\, d\, e] = \frac{\langle a b c d e \rangle^4}
     {\langle Y a b c d \rangle \langle Y b c d e \rangle \langle Y c d e a \rangle
      \langle Y d e a b \rangle \langle Y e a b c \rangle} ,

which is the canonical function of the simplex with these vertices.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.types import to_exact
from amplituhedron.forms.simplex import as_row
from amplituhedron.tree.brackets import bracket, z_bracket
from amplituhedron.tree.invariants import triangulation_size

__all__ = [
    "cyclic_invariance",
    "nmhv_tree",
    "nmhv_tree_bcfw",
    "num_bcfw_terms",
    "r_invariant",
    "six_term_identity",
]


def r_invariant(Y: Any, Z: Any, a: int, b: int, c: int, d: int, e: int) -> Fraction:
    """The R-invariant ``[a, b, c, d, e]`` at ``Y`` (exact; antisymmetric in its labels).

    References
    ----------
    [MasonSkinner2009], [ArkaniHamedTrnka2014]
    """
    B = to_exact(Z)
    if len(B[0]) != 5:
        raise ValidationError("R-invariants need bosonised twistors with five components")
    row = as_row(Y, 5)
    labels = (a, b, c, d, e)
    den = Fraction(1)
    for t in range(5):
        den *= bracket(row, B, tuple(labels[(t + s) % 5] for s in range(4)))
    if den == 0:
        raise DegeneracyError(f"Y lies on a pole of the R-invariant {labels}")
    return z_bracket(B, labels) ** 4 / den


def nmhv_tree(Y: Any, Z: Any) -> Fraction:
    r"""The NMHV tree as the sum of :math:`[1, i, i{+}1, j, j{+}1]` over :math:`2 \le i < j - 1 \le n - 2`."""
    n = len(to_exact(Z))
    terms = (r_invariant(Y, Z, 1, i, i + 1, j, j + 1) for i in range(2, n - 2) for j in range(i + 2, n))
    return sum(terms, Fraction(0))


def nmhv_tree_bcfw(Y: Any, Z: Any) -> Fraction:
    r"""The NMHV tree from the recursion :math:`A_n = A_{n-1} + \sum_{j=2}^{n-3} [n{-}1, n, 1, j, j{+}1]`.

    The recursion starts from :math:`A_5 = [1, 2, 3, 4, 5]`; :math:`A_{n-1}` uses the first
    :math:`n - 1` twistors.

    References
    ----------
    [BrittoCachazoFengWitten2005], [DrummondHenn2009]
    """
    B = to_exact(Z)
    n = len(B)
    if n < 5:
        raise ValidationError("the NMHV tree needs at least five particles")
    if n == 5:
        return r_invariant(Y, B, 1, 2, 3, 4, 5)
    new = sum((r_invariant(Y, B, n - 1, n, 1, j, j + 1) for j in range(2, n - 2)), Fraction(0))
    return nmhv_tree_bcfw(Y, B[: n - 1]) + new


def six_term_identity(Y: Any, Z: Any, labels: Sequence[int]) -> Fraction:
    """The alternating sum of the six R-invariants obtained by dropping one of six labels (it vanishes)."""
    six = tuple(labels)
    if len(set(six)) != 6:
        raise ValidationError("the identity needs six distinct labels")
    total = Fraction(0)
    for t in range(6):
        total += (-1) ** t * r_invariant(Y, Z, *(six[:t] + six[t + 1 :]))
    return total


def cyclic_invariance(Y: Any, Z: Any) -> bool:
    """Check that the NMHV tree is unchanged when the twistors are rotated by one step."""
    B = to_exact(Z)
    return nmhv_tree(Y, B) == nmhv_tree(Y, B[1:] + B[:1])


def num_bcfw_terms(n: int, k: int) -> int:
    """Number of BCFW terms of the N^kMHV tree with ``n`` particles (a Narayana number)."""
    return triangulation_size(n, k, 4)
