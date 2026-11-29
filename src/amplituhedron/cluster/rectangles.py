r"""The rectangles seed of the cluster structure on :math:`\mathrm{Gr}(k, n)`.

Vertices are the empty rectangle and the rectangles :math:`i \times j` inside a
:math:`k \times (n-k)` box; the vertex :math:`(i, j)` carries the Plücker coordinate with label
:math:`[1, k-i] \cup [k-i+j+1, k+j]`.
"""

from __future__ import annotations

from typing import Any

import sympy

from amplituhedron.cluster.quiver import Quiver
from amplituhedron.cluster.seed import Seed
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.grassmannian.minors import minor

__all__ = ["rectangle_label", "rectangles_quiver", "rectangles_seed", "rectangles_seed_symbolic"]


def rectangle_label(i: int, j: int, k: int) -> Subset:
    """Plücker label of the ``i x j`` rectangle (``(1, ..., k)`` for the empty one).

    Examples
    --------
    >>> rectangle_label(1, 1, 2), rectangle_label(0, 0, 2)
    ((1, 3), (1, 2))
    """
    return tuple(range(1, k - i + 1)) + tuple(range(k - i + j + 1, k + j + 1))


def rectangles_quiver(k: int, n: int) -> Quiver:
    """The quiver of the rectangles seed; vertex names are the Plücker labels.

    References
    ----------
    [Scott2006]
    """
    if not 0 < k < n:
        raise ValidationError(f"need 0 < k < n, got k={k}, n={n}")
    vertices = [(0, 0)] + [(i, j) for i in range(1, k + 1) for j in range(1, n - k + 1)]
    frozen = {v for v in vertices if v == (0, 0) or v[0] == k or v[1] == n - k}
    known = set(vertices)
    arrows = []

    def arrow(u: tuple[int, int], v: tuple[int, int]) -> None:
        if u in known and v in known and not (u in frozen and v in frozen):
            arrows.append((u, v))

    for i, j in vertices[1:]:
        arrow((i, j), (i, j + 1))
        arrow((i, j), (i + 1, j))
        arrow((i + 1, j + 1), (i, j))
    arrow((0, 0), (1, 1))
    label = {v: rectangle_label(v[0], v[1], k) for v in vertices}
    names = [label[v] for v in vertices]
    return Quiver.from_arrows(names, [(label[u], label[v]) for u, v in arrows], [label[v] for v in frozen])


def rectangles_seed(C: Any) -> Seed:
    """The rectangles seed evaluated on an exact ``k x n`` matrix."""
    A = to_exact(C)
    quiver = rectangles_quiver(len(A), len(A[0]))
    return Seed(quiver, [minor(A, label) for label in quiver.names])


def rectangles_seed_symbolic(k: int, n: int) -> Seed:
    """The rectangles seed with a symbol ``p_i1_..._ik`` for every Plücker label."""
    quiver = rectangles_quiver(k, n)
    return Seed(quiver, [sympy.Symbol("p_" + "_".join(str(a) for a in label)) for label in quiver.names])
