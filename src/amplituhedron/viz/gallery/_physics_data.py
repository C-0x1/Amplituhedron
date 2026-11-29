"""Private data for the amplitude figures: kinematic samples, soft limits, R-invariants, a loop slice."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from amplituhedron.core.exact_linalg import matmul
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.types import ExactMatrix
from amplituhedron.grassmannian.sampling import sample_many, sample_positive
from amplituhedron.physics.berends_giele import standard_amplitude
from amplituhedron.physics.dual_coordinates import hexagon_cross_ratios
from amplituhedron.physics.kinematics import random_kinematics
from amplituhedron.physics.limits import soft_limit_check
from amplituhedron.physics.loop_integrands import in_one_loop_amplituhedron, mhv_one_loop_integrand
from amplituhedron.physics.momentum_twistors import four_bracket, positive_twistors
from amplituhedron.physics.parke_taylor import mhv_amplitude
from amplituhedron.physics.r_invariants import nmhv_tree, r_invariant
from amplituhedron.tree.external_data import standard_data
from amplituhedron.tree.mapping import amplituhedron_map, chart_of, image_point

__all__: list[str] = []

PASCAL = [[1, 1, 1, 1], [1, 2, 3, 4], [1, 3, 6, 10], [1, 4, 10, 20]]  # determinant 1
SOFT_HELICITIES = (-1, -1, -1, 1, 1, 1)
SLICE_SEEDS = (2, 3, 5)
SLICE_WINDOW = ((Fraction(-27, 10), Fraction(13, 5)), (Fraction(-3, 5), Fraction(21, 10)))


def twistor_brackets(n: int) -> tuple[ExactMatrix, list[Fraction]]:
    """The standard positive configuration of ``n`` momentum twistors and all its ordered four-brackets."""
    Z = positive_twistors(n)
    return Z, [four_bracket(Z, *labels) for labels in combinations(range(1, n + 1), 4)]


def mhv_comparison(
    ns: tuple[int, ...] = (4, 5, 6, 7, 8), seeds: int = 8
) -> list[tuple[int, Fraction, Fraction]]:
    """For random kinematics: ``(n, Berends-Giele value, Parke-Taylor value)`` of the MHV amplitude."""
    rows = []
    for n in ns:
        helicities = [-1, -1] + [1] * (n - 2)
        for seed in range(seeds):
            kin = random_kinematics(n, seed=seed)
            rows.append((n, standard_amplitude(kin, helicities), mhv_amplitude(kin, 1, 2)))
    return rows


def soft_errors(seeds: tuple[int, ...] = (0, 1, 2)) -> tuple[list[Fraction], dict[int, list[Fraction]], Any]:
    """Errors of the soft theorem for a six-gluon NMHV amplitude, by seed, with the status of the check."""
    scales = [Fraction(1, 10**j) for j in range(1, 7)]
    reports = {
        seed: soft_limit_check(6, seed=seed, scales=scales, helicities=SOFT_HELICITIES) for seed in seeds
    }
    errors = {seed: report.value["errors"] for seed, report in reports.items()}
    return scales, errors, reports[seeds[0]].status


@lru_cache(maxsize=1)
def cross_ratio_cloud(count: int = 600) -> np.ndarray:
    """Hexagon cross-ratios ``(u, v, w)`` of ``count`` sampled positive configurations of six twistors.

    A positive ``6 x 4`` matrix is the transpose of a totally positive ``4 x 6`` matrix.  It is multiplied
    by a matrix of determinant one so that no angle bracket vanishes; cross-ratios do not change.
    """
    rows = []
    for sample in sample_many(4, 6, count, "bridge", 7):
        Z = matmul([list(column) for column in zip(*sample.matrix, strict=True)], PASCAL)
        rows.append([float(value) for value in hexagon_cross_ratios(Z)])
    return np.array(rows)


def r_terms(shift: int) -> tuple[list[tuple[tuple[int, ...], Fraction]], Fraction]:
    """The six R-invariants of the seven-point NMHV tree with reference label ``1 + shift``, and the tree.

    The point ``Y`` is the image of a sampled positive matrix, so it lies inside the amplituhedron.
    """
    Z = standard_data(AmplituhedronParams(n=7, k=1, m=4))
    Y = image_point(sample_positive(1, 7, "bridge", seed=3).matrix, Z).value
    terms = []
    for i in range(2, 6):
        for j in range(i + 2, 7):
            labels = tuple((label + shift - 1) % 7 + 1 for label in (1, i, i + 1, j, j + 1))
            terms.append((labels, r_invariant(Y, Z, *labels)))
    return terms, nmhv_tree(Y, Z)


@lru_cache(maxsize=1)
def loop_slice(columns: int = 72, rows: int = 37) -> dict[str, Any]:
    """The five-point one-loop MHV integrand on a plane of lines through three interior lines.

    Returns the window, the values (NaN where the line is outside the amplituhedron) and the mask.
    """
    Z = positive_twistors(5)
    anchors = [
        chart_of(amplituhedron_map(sample_positive(2, 5, "bridge", seed=s).matrix, Z)) for s in SLICE_SEEDS
    ]
    (s_low, s_high), (t_low, t_high) = SLICE_WINDOW
    values = np.full((rows, columns), np.nan)
    inside = np.zeros((rows, columns), dtype=bool)
    for r in range(rows):
        t = t_low + (t_high - t_low) * Fraction(2 * r + 1, 2 * rows)
        for c in range(columns):
            s = s_low + (s_high - s_low) * Fraction(2 * c + 1, 2 * columns)
            line = [
                [
                    a + s * (b - a) + t * (d - a)
                    for a, b, d in zip(*(anchor[row] for anchor in anchors), strict=True)
                ]
                for row in range(2)
            ]
            if in_one_loop_amplituhedron(line, Z):
                inside[r, c] = True
                values[r, c] = float(mhv_one_loop_integrand(line, Z))
    window = tuple(float(x) for x in (s_low, s_high, t_low, t_high))
    return {
        "window": window,
        "values": values,
        "inside": inside,
        "anchors": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
    }
