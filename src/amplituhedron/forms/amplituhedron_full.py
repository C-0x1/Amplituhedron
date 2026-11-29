r"""The canonical function of the amplituhedron with :math:`n = k + m`.

For :math:`n = k + m` the map :math:`C \mapsto C Z` identifies the amplituhedron with the
non-negative Grassmannian, and

.. math::

   \Omega(Y) = \frac{\det(Z)^m}{\prod_{i=1}^{n} \epsilon_i\,
               \langle Y\, i\; i{+}1 \dots i{+}m{-}1 \rangle}

with twisted cyclic labels (the label :math:`n + j` stands for :math:`(-1)^{k-1} Z_j`).  Each
factor equals :math:`\det Z` times a cyclically consecutive minor of :math:`C`, so it is positive
inside.  The signs :math:`\epsilon_i` are all :math:`+1` for even :math:`m`; for odd :math:`m`
they are :math:`(-1)^{n-i}` when the labels do not wrap around and :math:`(-1)^{j}` when
:math:`j` labels wrap.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.types import to_exact
from amplituhedron.tree.brackets import twisted_bracket

__all__ = ["canonical_function_full", "consecutive_factors"]


def consecutive_factors(Y: Any, Z: Any, m: int) -> list[Fraction]:
    """The ``n`` sign-corrected twisted brackets of consecutive labels (positive inside)."""
    A, B = to_exact(Y), to_exact(Z)
    k, n = len(A), len(B)
    if n != k + m or len(B[0]) != n:
        raise ValidationError(f"this formula needs a square Z with n = k + m, got n={n}, k={k}, m={m}")
    factors = []
    for i in range(1, n + 1):
        wrapped = max(0, i + m - 1 - n)
        exponent = wrapped * (m - 1 - wrapped) if wrapped else m * (n - i - m + 1)
        factors.append((-1) ** exponent * twisted_bracket(A, B, range(i, i + m), k))
    return factors


def canonical_function_full(Y: Any, Z: Any, m: int) -> Fraction:
    """Canonical function at ``Y`` for ``n = k + m`` (exact); positive inside for positive ``Z``.

    References
    ----------
    [ArkaniHamedTrnka2014], [ArkaniHamedBaiLam2017]

    Raises
    ------
    ValidationError
        If ``n != k + m``.
    DegeneracyError
        If ``Y`` lies on a facet.
    """
    den = Fraction(1)
    for factor in consecutive_factors(Y, Z, m):
        den *= factor
    if den == 0:
        raise DegeneracyError("Y lies on a facet of the amplituhedron")
    return det(Z) ** m / den
