r"""Boundary stratifications of tree amplituhedra.

Two cases are exact: for :math:`k = 1` the strata are the faces of a cyclic polytope, and for
:math:`n = k + m` they are the positroid cells.  For other parameters the strata are searched for
among the images of positroid cells with the procedure of [LukowskiMoerman2021]; the result is
labelled experimental.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.oh import bases_of_cell
from amplituhedron.tree.cyclic_polytope import faces
from amplituhedron.tree.facets import vanishing_facets
from amplituhedron.tree.image_dimension import cell_image_dimension

__all__ = [
    "CandidateStratum",
    "candidate_strata",
    "euler_characteristic",
    "grassmannian_strata",
    "polytope_strata",
    "strata_report",
]
__features__ = ("R19",)


@dataclass(frozen=True)
class CandidateStratum:
    """A stratum found from images of positroid cells.

    Parameters
    ----------
    dimension
        Dimension of the stratum.
    representative
        The largest positroid cell whose image is dense in the stratum.
    vanishing
        The facet brackets that vanish on the stratum.
    parents
        Number of strata one dimension higher that contain it.
    """

    dimension: int
    representative: AffinePermutation
    vanishing: tuple[Subset, ...]
    parents: int


def polytope_strata(n: int, m: int, include_interior: bool = False) -> dict[int, list[Subset]]:
    """Faces of the cyclic polytope ``C(n, m)`` by dimension (``k = 1``).

    References
    ----------
    [Gale1963]
    """
    out = {d: faces(n, m, d) for d in range(m)}
    if include_interior:
        out[m] = [tuple(range(1, n + 1))]
    return out


def grassmannian_strata(k: int, n: int) -> dict[int, list[AffinePermutation]]:
    """Positroid cells by dimension: the strata of the amplituhedron with ``n = k + m``.

    References
    ----------
    [Postnikov2006]
    """
    out: dict[int, list[AffinePermutation]] = {}
    for f in enumerate_cells(k, n):
        out.setdefault(f.dimension(), []).append(f)
    return dict(sorted(out.items()))


def candidate_strata(k: int, n: int, Z: Any, m: int) -> dict[int, list[CandidateStratum]]:
    r"""Experimental stratification for general parameters, including the interior.

    1. The image dimension of every positroid cell is computed.
    2. A cell is a possible representative when every cell covering it in the closure order has
       an image of larger dimension.
    3. The interior is represented by the top cell; representatives of dimension
       :math:`km - 1` are facets when a facet bracket vanishes on their image.
    4. Going down in dimension, a representative is kept when it lies in the closure of at
       least two strata one dimension higher; the others are walls of a subdivision of a
       single stratum.

    The procedure needs the facet brackets, so it is available for :math:`k = 1` and for
    :math:`m = 2, 4`.

    Notes
    -----
    Validation.  The procedure reproduces the face numbers of cyclic polytopes, of the
    non-negative Grassmannian for :math:`n = k + m`, and the numbers
    :math:`(15, 30, 21, 6, 1)` reported for :math:`\mathcal{A}_{6,2,2}`; for :math:`m = 2` the
    alternating sum of the counts is one in every case tried, as proved in [Lukowski2019].  For
    :math:`m = 4` with :math:`k \ge 2` and :math:`n > k + 4` there is no independent check: for
    :math:`(n, k, m) = (7, 2, 4)` the counts are :math:`(21, 105, 245, 343, 280, 168, 70, 14, 1)`
    with alternating sum :math:`-13`, so there the output is a list of candidates and not an
    established face poset.

    References
    ----------
    [LukowskiMoerman2021], [Lukowski2019]
    """
    B = to_exact(Z)
    cells = enumerate_cells(k, n)
    dim = {f: cell_image_dimension(f, B, m) for f in cells}
    covers: dict[AffinePermutation, list[AffinePermutation]] = {f: [] for f in cells}
    for g in cells:
        for f in boundary_cells(g):
            covers[f].append(g)
    maximal = [f for f in cells if all(dim[g] > dim[f] for g in covers[f])]
    top = k * m
    out: dict[int, list[CandidateStratum]] = {
        top: [CandidateStratum(top, f, (), 0) for f in maximal if dim[f] == top]
    }
    level: list[CandidateStratum] = []
    for f in maximal:
        vanishing = tuple(vanishing_facets(f, B, m)) if dim[f] == top - 1 else ()
        if vanishing:
            level.append(CandidateStratum(top - 1, f, vanishing, 1))
    if top >= 1:
        out[top - 1] = level
    for d in range(top - 2, -1, -1):
        above = [bases_of_cell(s.representative) for s in out[d + 1]]
        level = []
        for f in maximal:
            if dim[f] != d:
                continue
            bases = bases_of_cell(f)
            parents = sum(1 for upper in above if bases <= upper)
            if parents >= 2:
                level.append(CandidateStratum(d, f, tuple(vanishing_facets(f, B, m)), parents))
        out[d] = level
    return dict(sorted(out.items()))


def euler_characteristic(strata: Mapping[int, Sequence[Any]]) -> int:
    """Alternating sum of the numbers of strata by dimension."""
    return sum((-1) ** d * len(items) for d, items in strata.items())


def strata_report(k: int, n: int, Z: Any, m: int) -> Result[dict[str, Any]]:
    """Strata (with the interior), f-vector and Euler characteristic with the status of the method.

    The status is ``theorem`` for ``k = 1``, ``exact`` for ``n = k + m`` and ``experimental``
    otherwise.
    """
    strata: Mapping[int, Sequence[Any]]
    if k == 1:
        strata = polytope_strata(n, m, include_interior=True)
        provenance = Provenance(
            Status.THEOREM,
            "Gale evenness for cyclic polytopes",
            assumptions=("Z has positive ordered maximal minors",),
            references=("Gale1963", "ArkaniHamedTrnka2014"),
        )
    elif n == k + m:
        strata = grassmannian_strata(k, n)
        provenance = Provenance(Status.EXACT, "positroid stratification", references=("Postnikov2006",))
    else:
        strata = candidate_strata(k, n, Z, m)
        provenance = Provenance(
            Status.EXPERIMENTAL,
            "maximal cells by image dimension, facet brackets and the two-parent rule",
            assumptions=(
                "image dimensions and vanishing brackets are evaluated exactly at random points",
                "the facets are the zero sets of the known facet brackets",
                "a stratum of codimension at least two lies in two or more strata one dimension higher",
                "for m = 4 the facet brackets are conjectural and the list has no independent validation",
            ),
            references=("LukowskiMoerman2021", "Lukowski2019"),
        )
    top = max(strata) if strata else -1
    report = {
        "strata": dict(strata),
        "f_vector": [len(strata.get(d, ())) for d in range(top + 1)],
        "euler_characteristic": euler_characteristic(strata),
    }
    return Result(report, provenance)
