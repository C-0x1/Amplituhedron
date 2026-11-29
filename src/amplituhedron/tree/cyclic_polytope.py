r"""The :math:`k = 1` amplituhedron: cyclic polytopes.

For :math:`k = 1` the amplituhedron is the convex hull of the rows of :math:`Z` in projective
space, a cyclic polytope :math:`C(n, m)` whose facets are given by Gale's evenness condition.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Any

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.core.types import Subset, to_exact

__all__ = [
    "contains_point",
    "f_vector",
    "faces",
    "fan_triangulation",
    "gale_facets",
    "is_neighborly",
    "num_facets",
]
__features__ = ("R19",)


def gale_facets(n: int, m: int) -> list[Subset]:
    """Facets of the cyclic polytope ``C(n, m)`` as sorted ``m``-subsets of ``1..n``.

    A subset ``S`` is a facet exactly when, for all ``i < j`` outside ``S``, the number of elements
    of ``S`` strictly between ``i`` and ``j`` is even.

    References
    ----------
    [Gale1963]

    Examples
    --------
    >>> gale_facets(5, 2)
    [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5)]
    """
    if not 1 <= m < n:
        raise ValidationError(f"need 1 <= m < n, got n={n}, m={m}")
    out = []
    for S in combinations(range(1, n + 1), m):
        rest = [x for x in range(1, n + 1) if x not in S]
        if all(sum(1 for s in S if i < s < j) % 2 == 0 for i, j in combinations(rest, 2)):
            out.append(S)
    return out


def num_facets(n: int, m: int) -> int:
    """Number of facets of ``C(n, m)``."""
    return len(gale_facets(n, m))


def faces(n: int, m: int, d: int) -> list[Subset]:
    """The ``d``-dimensional faces: the ``(d + 1)``-subsets contained in a facet.

    This is valid because cyclic polytopes are simplicial.
    """
    if not 0 <= d <= m - 1:
        raise ValidationError(f"faces of the boundary have dimension 0..{m - 1}, got {d}")
    found = {S for F in gale_facets(n, m) for S in combinations(F, d + 1)}
    return sorted(found)


def f_vector(n: int, m: int) -> list[int]:
    """Numbers of faces of dimension ``0, ..., m - 1``.

    Examples
    --------
    >>> f_vector(6, 4)
    [6, 15, 18, 9]
    """
    return [len(faces(n, m, d)) for d in range(m)]


def is_neighborly(n: int, m: int) -> bool:
    """Return ``True`` when every ``floor(m / 2)``-subset of vertices spans a face."""
    size = m // 2
    return size == 0 or len(faces(n, m, size - 1)) == comb(n, size)


def contains_point(Y: Any, Z: Any) -> bool:
    """Test whether ``Y`` lies in the interior of the polytope with vertices the rows of ``Z``.

    For every facet ``F`` the bracket ``det[Y; Z_F]`` must be non-zero and have the same sign as
    ``det[Z_v; Z_F]`` for a vertex ``v`` outside ``F``.  The point is projective: ``Y`` and ``-Y``
    give the same answer.
    """
    B = to_exact(Z)
    row = to_exact(Y if isinstance(Y[0], (list, tuple)) or hasattr(Y[0], "shape") else [Y])
    n, m = len(B), len(B[0]) - 1
    if len(row) != 1 or len(row[0]) != m + 1:
        raise DimensionError(f"Y must be a single vector with {m + 1} entries")
    signs = set()
    for F in gale_facets(n, m):
        v = next(x for x in range(1, n + 1) if x not in F)
        rows = [B[a - 1] for a in F]
        value, orientation = det(row + rows), det([B[v - 1], *rows])
        if value == 0 or orientation == 0:
            return False
        signs.add((value > 0) == (orientation > 0))
    return len(signs) == 1


def fan_triangulation(n: int, m: int, ref: int = 1) -> list[Subset]:
    """Simplices of the triangulation that joins the vertex ``ref`` to every facet not containing it.

    Examples
    --------
    >>> fan_triangulation(5, 2)
    [(1, 2, 3), (1, 3, 4), (1, 4, 5)]
    """
    if not 1 <= ref <= n:
        raise ValidationError(f"reference vertex {ref} is not in 1..{n}")
    return [tuple(sorted((ref, *F))) for F in gale_facets(n, m) if ref not in F]
