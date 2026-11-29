"""Tilings of amplituhedra by images of positroid cells and their validation by sampling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.tree.image_dimension import cell_image_dimension
from amplituhedron.tree.m2_cells import in_kermit_cell, kermit_affine, kermit_cells
from amplituhedron.tree.mapping import amplituhedron_map

__all__ = ["Tiling", "kermit_tiling", "validate_tiling"]

Locator = Callable[[Any, Any, Any], bool]


@dataclass(frozen=True)
class Tiling:
    """A collection of positroid cells whose images are meant to tile an amplituhedron.

    Parameters
    ----------
    cells
        The positroid cells.
    params
        Parameters of the amplituhedron.
    name
        Display name.
    keys
        One label per cell handed to the locator (defaults to the cells themselves).
    locate
        Function ``locate(Y, Z, key) -> bool`` deciding whether ``Y`` lies in the image of a cell.
    """

    cells: tuple[AffinePermutation, ...]
    params: AmplituhedronParams
    name: str = "tiling"
    keys: tuple[Any, ...] | None = None
    locate: Locator | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cells", tuple(self.cells))
        object.__setattr__(self, "keys", tuple(self.cells if self.keys is None else self.keys))
        if len(self.keys or ()) != len(self.cells):
            raise ValidationError("a tiling needs exactly one key per cell")

    def without(self, index: int) -> Tiling:
        """The tiling with the cell at position ``index`` removed."""
        keys = self.keys or ()
        cells = self.cells[:index] + self.cells[index + 1 :]
        return Tiling(cells, self.params, self.name, keys[:index] + keys[index + 1 :], self.locate)


def kermit_tiling(n: int, k: int) -> Tiling:
    """The kermit triangulation of the ``m = 2`` amplituhedron with its exact locator.

    References
    ----------
    [ArkaniHamedThomasTrnka2018], [BaoHe2019]
    """
    keys = tuple(kermit_cells(n, k))
    cells = tuple(kermit_affine(cell, n) for cell in keys)
    return Tiling(cells, AmplituhedronParams(n, k, 2), "kermit", keys, in_kermit_cell)


def validate_tiling(
    tiling: Tiling,
    Z: Any,
    samples: int = 200,
    seed: int = 0,
    locate: Locator | None = None,
    method: str = "wide",
) -> Result[dict[str, Any]]:
    """Check a tiling on seeded interior points.

    1. Every cell must have an image of full dimension ``k m``.
    2. For ``samples`` images of totally positive matrices (sampling law ``method``) the cells
       containing the point are counted with the locator.  ``coverage`` is the fraction of points
       in at least one cell and ``overlaps`` the fraction in at least two.

    A tiling has coverage one and no overlaps.  All evaluations are exact, but the conclusion
    rests on finitely many sample points and is not a proof; cells that receive no sample point
    (see ``hits_per_cell``) have not been tested at all.  Points that fall exactly on a wall
    between two cells belong to neither and would lower the coverage, which the default sampling
    law avoids by using generic rational parameters.
    """
    finder = locate or tiling.locate
    if finder is None:
        raise ValidationError("a locator locate(Y, Z, key) -> bool is required")
    params = tiling.params
    B = to_exact(Z)
    dims = [cell_image_dimension(f, B, params.m) for f in tiling.cells]
    keys = tiling.keys or ()
    hits = []
    for sample in sample_many(params.k, params.n, samples, method, seed):
        Y = amplituhedron_map(sample.matrix, B)
        hits.append([index for index, key in enumerate(keys) if finder(Y, B, key)])
    total = max(len(hits), 1)
    report = {
        "name": tiling.name,
        "num_cells": len(tiling.cells),
        "image_dimensions": dims,
        "full_dimensional": all(d == params.dimension for d in dims),
        "samples": len(hits),
        "coverage": sum(1 for h in hits if h) / total,
        "overlaps": sum(1 for h in hits if len(h) >= 2) / total,
        "hits_per_cell": [sum(1 for h in hits if index in h) for index in range(len(keys))],
        "method": method,
    }
    provenance = Provenance(
        Status.NUMERIC,
        "exact membership of sampled interior points",
        assumptions=(f"evidence from {len(hits)} sample point(s) of the law {method!r}; not a proof",),
    )
    return Result(report, provenance)
