r"""Comparison of external data: projective invariants, equivalence and combinatorial type.

For :math:`n` points in :math:`\mathbb{P}^{d-1}` (:math:`d = k + m`) whose first :math:`d + 1`
points are in general position, the ratios

.. math::

   r_j(p) = \frac{\langle F \setminus j,\, p \rangle \langle F \setminus (j{+}1),\, d{+}1 \rangle}
                 {\langle F \setminus (j{+}1),\, p \rangle \langle F \setminus j,\, d{+}1 \rangle},
   \qquad F = \{1, \dots, d\},\ 1 \le j < d,\ d + 2 \le p \le n,

are invariant under :math:`Z \mapsto D Z G` with :math:`D` diagonal and :math:`G` invertible, and they
determine the configuration up to these transformations.  For :math:`d = 2` they are the classical
cross-ratios :math:`\langle a c \rangle \langle b d \rangle / (\langle a d \rangle \langle b c \rangle)`
of the points :math:`(a, b, c, d) = (1, 2, 3, p)`.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.tree.brackets import z_bracket
from amplituhedron.tree.facets import vanishing_facets
from amplituhedron.tree.image_dimension import cell_image_dimension
from amplituhedron.tree.point_cloud import sample_images

__all__ = [
    "combinatorial_type",
    "compare_configurations",
    "cross_ratio_invariants",
    "projectively_equivalent",
]
__features__ = ("R20",)


def cross_ratio_invariants(Z: Any) -> dict[tuple[int, int], Fraction]:
    """The invariants ``r_j(p)`` of the module documentation, keyed by ``(p, j)``.

    Raises
    ------
    DegeneracyError
        If a bracket in a denominator vanishes.

    Examples
    --------
    >>> cross_ratio_invariants([[1, 0], [1, 1], [1, 2], [1, 3]])
    {(4, 1): Fraction(4, 3)}
    """
    B = to_exact(Z)
    n, d = len(B), len(B[0])
    frame = tuple(range(1, d + 1))
    out: dict[tuple[int, int], Fraction] = {}
    for p in range(d + 2, n + 1):
        for j in range(1, d):
            without_j = tuple(a for a in frame if a != j)
            without_next = tuple(a for a in frame if a != j + 1)
            den = z_bracket(B, (*without_next, p)) * z_bracket(B, (*without_j, d + 1))
            if den == 0:
                raise DegeneracyError("the rows of Z are not in general position with respect to the frame")
            out[(p, j)] = z_bracket(B, (*without_j, p)) * z_bracket(B, (*without_next, d + 1)) / den
    return out


def projectively_equivalent(Z1: Any, Z2: Any) -> bool:
    """Decide whether ``Z2 = D Z1 G`` for a diagonal ``D`` and an invertible ``G`` (exact).

    The decision compares the complete set of invariants, which is valid when the first ``d + 1``
    rows are in general position.  For positive data ``D`` can then be chosen positive and
    ``det G > 0``.
    """
    A, B = to_exact(Z1), to_exact(Z2)
    if (len(A), len(A[0])) != (len(B), len(B[0])):
        return False
    return cross_ratio_invariants(A) == cross_ratio_invariants(B)


def combinatorial_type(k: int, n: int, Z: Any, m: int) -> list[tuple[Subset, int, tuple[Subset, ...]]]:
    """Sorted list of ``(cell, image dimension, vanishing facet brackets)`` over all positroid cells."""
    B = to_exact(Z)
    rows = []
    for f in enumerate_cells(k, n):
        rows.append((f.values, cell_image_dimension(f, B, m), tuple(vanishing_facets(f, B, m))))
    return sorted(rows)


def compare_configurations(
    Z1: Any, Z2: Any, params: AmplituhedronParams, count: int = 50, seed: int = 0
) -> dict[str, Any]:
    """Compare two sets of external data for the same parameters.

    Reports projective equivalence (exact), equality of the combinatorial types (exact evaluation
    at random points) and the Hausdorff distance between the chart point clouds obtained from the
    same seeded sample of matrices ``C`` (numeric; it depends on the chart and is not a projective
    invariant).
    """
    from scipy.spatial.distance import directed_hausdorff

    k, n, m = params.k, params.n, params.m
    cloud1 = sample_images(params, Z1, count, seed)["coords"]
    cloud2 = sample_images(params, Z2, count, seed)["coords"]
    distance = max(directed_hausdorff(cloud1, cloud2)[0], directed_hausdorff(cloud2, cloud1)[0])
    return {
        "projectively_equivalent": projectively_equivalent(Z1, Z2),
        "same_combinatorial_type": combinatorial_type(k, n, Z1, m) == combinatorial_type(k, n, Z2, m),
        "hausdorff_distance": float(distance),
        "count": count,
        "seed": seed,
    }
