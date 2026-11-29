r"""The moment-curve (Vandermonde) parameterisation of totally positive points.

For :math:`t_1 < \dots < t_n` the matrix with entries :math:`t_j^{\,r}` (:math:`r = 0..k-1`) has
all maximal minors positive, since each is a Vandermonde determinant.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import ExactMatrix, to_fraction

__all__ = ["is_increasing", "moment_matrix", "vandermonde_minor"]


def is_increasing(ts: Sequence[Any]) -> bool:
    """Return ``True`` when the parameters are strictly increasing."""
    values = [to_fraction(t) for t in ts]
    return all(a < b for a, b in itertools.pairwise(values))


def moment_matrix(ts: Sequence[Any], k: int) -> ExactMatrix:
    """The ``k x n`` matrix with entry ``ts[j] ** r`` in row ``r`` (``r = 0..k-1``).

    Raises
    ------
    ValidationError
        If the parameters are not strictly increasing.

    Examples
    --------
    >>> moment_matrix([1, 2, 3], 2) == [[1, 1, 1], [1, 2, 3]]
    True
    """
    if not is_increasing(ts):
        raise ValidationError("moment-curve parameters must be strictly increasing")
    values = [to_fraction(t) for t in ts]
    return [[t**r for t in values] for r in range(k)]


def vandermonde_minor(ts: Sequence[Any], I: Sequence[int]) -> Fraction:
    r"""Closed form :math:`\prod_{a<b \in I} (t_b - t_a)` of the minor on the labels ``I``."""
    values = [to_fraction(ts[i - 1]) for i in sorted(I)]
    out = Fraction(1)
    for a in range(len(values)):
        for b in range(a + 1, len(values)):
            out *= values[b] - values[a]
    return out
