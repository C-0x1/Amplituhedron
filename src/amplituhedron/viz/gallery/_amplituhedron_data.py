"""Private data for the amplituhedron figures: a pentagon, sampled clouds and their kermit cells."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Any

from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.types import ExactMatrix, Subset
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.tree.brackets import z_bracket
from amplituhedron.tree.cyclic_polytope import fan_triangulation
from amplituhedron.tree.degenerations import collinear_limit, degeneration_report
from amplituhedron.tree.external_data import moment_curve_data, standard_data
from amplituhedron.tree.m2_cells import in_kermit_cell, kermit_cells
from amplituhedron.tree.mapping import amplituhedron_map, image_point
from amplituhedron.tree.membership import membership_report
from amplituhedron.tree.point_cloud import sample_images

__all__: list[str] = []

PENTAGON: ExactMatrix = [
    [Fraction(1), Fraction(x), Fraction(y)] for x, y in ((0, 4), (4, 0), (10, 1), (12, 6), (6, 10))
]
CLOUD_PARAMS = AmplituhedronParams(n=6, k=2, m=2)
CLOUD_SIZE = 600
OUTSIDE_C = [[1, 0, -1, 0, 0, 0], [0, 1, 0, 0, 0, 1]]  # not totally nonnegative


def fan_areas(ref: int) -> list[tuple[Subset, Fraction]]:
    """Triangles of the fan of the pentagon from vertex ``ref`` with their exact areas (half a bracket)."""
    return [(t, z_bracket(PENTAGON, t) / 2) for t in fan_triangulation(5, 2, ref=ref)]


@lru_cache(maxsize=1)
def cloud() -> dict[str, Any]:
    """600 sampled points of A(6, 2, 2) over moment-curve data, with the kermit cell of each point."""
    data = moment_curve_data([Fraction(j, 5) for j in (-5, -3, -1, 1, 3, 5)], 4)
    sample = sample_images(CLOUD_PARAMS, data, CLOUD_SIZE, seed=1, method="wide")
    cells = kermit_cells(CLOUD_PARAMS.n, CLOUD_PARAMS.k)
    located: list[list[Subset]] = [
        [cell for cell in cells if in_kermit_cell(Y, data, cell)] for Y in sample["exact_Y"]
    ]
    return {"data": data, "coords": sample["coords"], "cells": cells, "located": located}


def flip_cases() -> list[tuple[str, Any]]:
    """Membership reports of a point inside A(6, 2, 2) and of the image of a non-positive matrix."""
    Z = standard_data(CLOUD_PARAMS)
    inside = image_point(sample_positive(2, 6, "bridge", seed=4).matrix, Z).value
    outside = amplituhedron_map(OUTSIDE_C, Z)
    return [("inside", membership_report(inside, Z, 2)), ("outside", membership_report(outside, Z, 2))]


def collinear_family() -> tuple[list[Fraction], Any]:
    """Facet brackets of a fixed C while Z_3 slides onto Z_2: the values of t and the report."""
    Z = standard_data(AmplituhedronParams(n=5, k=2, m=2))
    C = sample_positive(2, 5, "bridge", seed=1).matrix
    ts = [Fraction(1, 2**j) for j in range(0, 13)]
    return ts, degeneration_report(lambda t: collinear_limit(Z, 2, t), ts, C, 2)
