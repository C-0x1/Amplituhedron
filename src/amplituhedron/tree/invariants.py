r"""Numerical invariants of tree amplituhedra.

Each invariant states where it applies and how firmly it is known; see
:func:`invariant_catalogue`.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.tree.cyclic_polytope import num_facets
from amplituhedron.tree.strata import strata_report

__all__ = [
    "dual_volume_k1",
    "euler_invariant",
    "f_vector_invariant",
    "invariant_catalogue",
    "num_facets_invariant",
    "triangulation_size",
    "triangulation_size_provenance",
]
__features__ = ("R24",)


def invariant_catalogue() -> list[dict[str, str]]:
    """Name, definition, applicability and status of every invariant in this module."""
    return [
        {
            "name": "f_vector_invariant",
            "definition": "numbers of strata by dimension, interior included",
            "applicability": "k = 1 and n = k + m exactly; m = 2, 4 by an experimental procedure",
            "status": "theorem / exact / experimental",
        },
        {
            "name": "euler_invariant",
            "definition": "alternating sum of the f-vector",
            "applicability": "as for the f-vector; equal to one for m = 2",
            "status": "theorem / exact / experimental",
        },
        {
            "name": "num_facets_invariant",
            "definition": "number of codimension-one strata",
            "applicability": "k = 1 (Gale evenness), n = k + m (n facets), m = 2 (n facets)",
            "status": "theorem",
        },
        {
            "name": "triangulation_size",
            "definition": "number of cells of the standard triangulation",
            "applicability": "m = 1: C(n-1, k); m = 2: C(n-2, k); m = 4: Narayana number N(n-3, k+1)",
            "status": "theorem",
        },
        {
            "name": "dual_volume_k1",
            "definition": "canonical function of the cyclic polytope at a point Y",
            "applicability": "k = 1",
            "status": "exact",
        },
    ]


def f_vector_invariant(k: int, n: int, Z: Any, m: int) -> Result[list[int]]:
    """Numbers of strata by dimension (see :func:`amplituhedron.tree.strata.strata_report`)."""
    return strata_report(k, n, Z, m).map(lambda report: list(report["f_vector"]))


def euler_invariant(k: int, n: int, Z: Any, m: int) -> Result[int]:
    """Alternating sum of the numbers of strata."""
    return strata_report(k, n, Z, m).map(lambda report: int(report["euler_characteristic"]))


def num_facets_invariant(n: int, k: int, m: int) -> int:
    """Number of facets in the cases where it is established.

    ``k = 1``: the Gale count (``n (n - 3) / 2`` for ``m = 4``); ``n = k + m``: ``n``;
    ``m = 2``: ``n``.

    References
    ----------
    [Gale1963], [Postnikov2006], [Lukowski2019]
    """
    if k == 1 and n > m:
        return num_facets(n, m)
    if (n == k + m and k > 0) or (m == 2 and n >= k + 2 and k >= 1):
        return n
    raise ValidationError(f"the number of facets is not established for n={n}, k={k}, m={m}")


def triangulation_size(n: int, k: int, m: int) -> int:
    r"""Number of cells of the standard triangulation of :math:`\mathcal{A}_{n,k,m}`.

    ``m = 1``: :math:`\binom{n-1}{k}`; ``m = 2``: :math:`\binom{n-2}{k}`; ``m = 4``: the Narayana
    number :math:`N(n-3, k+1) = \binom{n-3}{k+1}\binom{n-3}{k} / (n-3)`, the number of BCFW cells.

    References
    ----------
    [KarpWilliams2019], [BaoHe2019], [EvenZoharLakrecTessler2021]

    Examples
    --------
    >>> triangulation_size(8, 2, 4), triangulation_size(6, 2, 2)
    (20, 6)
    """
    if k < 0 or n < k + m:
        raise ValidationError(f"need 0 <= k <= n - m, got n={n}, k={k}, m={m}")
    if m == 1:
        return comb(n - 1, k)
    if m == 2:
        return comb(n - 2, k)
    if m == 4:
        return comb(n - 3, k + 1) * comb(n - 3, k) // (n - 3)
    raise ValidationError(f"triangulation sizes are available for m = 1, 2, 4, got m = {m}")


def triangulation_size_provenance(m: int) -> Provenance:
    """Status and references of :func:`triangulation_size` for the given ``m``."""
    sources = {
        1: ("KarpWilliams2019",),
        2: ("ArkaniHamedThomasTrnka2018", "BaoHe2019", "ParisiShermanBennettWilliams2023"),
        4: ("EvenZoharLakrecTessler2021",),
    }
    if m not in sources:
        raise ValidationError(f"triangulation sizes are available for m = 1, 2, 4, got m = {m}")
    note = "counts the cells of the standard (BCFW-type) triangulation"
    return Provenance(Status.THEOREM, "closed formula", assumptions=(note,), references=sources[m])


def dual_volume_k1(Y: Any, Z: Any) -> Fraction:
    """Canonical function of the ``k = 1`` amplituhedron at ``Y`` (exact).

    Examples
    --------
    >>> dual_volume_k1([[15, 40, 130]], [[1, t, t * t] for t in range(5)])
    Fraction(13, 18000)
    """
    from amplituhedron.forms.amplituhedron_k1 import omega_k1

    return omega_k1(Y, Z).value
