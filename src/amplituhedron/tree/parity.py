r"""Parity duality :math:`k \leftrightarrow n - k - m` of amplituhedra.

For even :math:`m`, triangulations of :math:`\mathcal{A}_{n,k,m}` correspond to triangulations of
:math:`\mathcal{A}_{n,n-k-m,m}`; in particular the standard triangulations have equally many cells.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.tree.invariants import triangulation_size

__all__ = ["parity_dual_params", "parity_table", "triangulation_sizes_match"]


def parity_dual_params(params: AmplituhedronParams) -> AmplituhedronParams:
    """The parameters ``(n, n - k - m, m)`` of the parity-dual amplituhedron.

    References
    ----------
    [GalashinLam2020]

    Examples
    --------
    >>> parity_dual_params(AmplituhedronParams(8, 1, 4)).k
    3
    """
    return AmplituhedronParams(params.n, params.n - params.k - params.m, params.m, params.loops)


def triangulation_sizes_match(n: int, k: int, m: int) -> bool:
    """Check that the standard triangulations of the two dual amplituhedra have equally many cells."""
    return triangulation_size(n, k, m) == triangulation_size(n, n - k - m, m)


def parity_table(n: int, m: int) -> list[dict[str, Any]]:
    """One row per ``k = 0, ..., n - m``: the dual ``k``, both triangulation sizes and a match flag."""
    rows = []
    for k in range(n - m + 1):
        dual = n - k - m
        size, dual_size = triangulation_size(n, k, m), triangulation_size(n, dual, m)
        rows.append(
            {"k": k, "dual_k": dual, "size": size, "dual_size": dual_size, "match": size == dual_size}
        )
    return rows
