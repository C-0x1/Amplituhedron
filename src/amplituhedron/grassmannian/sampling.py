"""Reproducible sampling of totally positive points.

None of the sampling laws is uniform with respect to a canonical measure; each is the image of a
simple law on the parameters of one parameterisation and is documented by
:func:`describe_distribution`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng, random_positive_fraction, spawn_seeds
from amplituhedron.core.types import ExactMatrix, to_float
from amplituhedron.grassmannian.tp_embedding import embed
from amplituhedron.grassmannian.tp_matrices import random_tp_matrix
from amplituhedron.grassmannian.vandermonde import moment_matrix

__all__ = ["PositiveSample", "describe_distribution", "sample_many", "sample_positive", "to_float_array"]
__features__ = ("R08", "R38")

_NOT_UNIFORM = " This law is not uniform with respect to any canonical measure."
_DESCRIPTIONS = {
    "cauchy": "Cauchy matrix 1/(x_i + y_j) with nodes given by cumulative sums of random positive rationals,"
    " embedded as [Id | B]." + _NOT_UNIFORM,
    "moment": "Points on the moment curve at cumulative sums of random positive rationals;"
    " the samples lie on a low-dimensional family." + _NOT_UNIFORM,
    "bridge": "Bridge coordinates of the top cell drawn as independent random positive rationals."
    + _NOT_UNIFORM,
    "wide": "Bridge coordinates of the top cell with magnitudes spread over 2^-8 .. 2^8 and generic"
    " rational factors; it reaches much more of the cell than the other laws and avoids special"
    " positions." + _NOT_UNIFORM,
}


def _wide_fraction(rng: np.random.Generator) -> Fraction:
    generic = Fraction(int(rng.integers(100_000, 200_000)), int(rng.integers(100_000, 200_000)))
    return Fraction(2) ** int(rng.integers(-8, 9)) * generic


@dataclass(frozen=True)
class PositiveSample:
    """A sampled totally positive point with everything needed to reproduce it.

    Parameters
    ----------
    matrix
        The exact ``k x n`` matrix.
    method
        Name of the parameterisation.
    parameters
        The parameter values that were drawn.
    seed
        The seed used.
    """

    matrix: ExactMatrix
    method: str
    parameters: dict[str, Any]
    seed: int


def describe_distribution(method: str) -> str:
    """Describe the sampling law of a method and its limitations."""
    if method not in _DESCRIPTIONS:
        raise ValidationError(f"unknown sampling method {method!r}; choose from {sorted(_DESCRIPTIONS)}")
    return _DESCRIPTIONS[method]


def sample_positive(k: int, n: int, method: str = "cauchy", seed: int | None = None) -> PositiveSample:
    """Sample one totally positive point of ``Gr(k, n)`` (``0 < k < n``)."""
    describe_distribution(method)
    if not 0 < k < n:
        raise ValidationError(f"need 0 < k < n, got k={k}, n={n}")
    used = get_config().seed if seed is None else seed
    rng = make_rng(used)
    if method == "cauchy":
        A = random_tp_matrix(k, n - k, rng)
        return PositiveSample(embed(A), method, {"cauchy_block": A}, used)
    if method == "moment":
        ts, total = [], Fraction(0)
        for _ in range(n):
            total += random_positive_fraction(rng)
            ts.append(total)
        return PositiveSample(moment_matrix(ts, k), method, {"ts": ts}, used)
    try:
        from amplituhedron.positroids.bridges import bridge_matrix
    except ImportError as exc:  # pragma: no cover - only before the positroid engine exists
        raise ValidationError("the bridge methods need amplituhedron.positroids.bridges") from exc
    draw = _wide_fraction if method == "wide" else random_positive_fraction
    alphas = [draw(rng) for _ in range(k * (n - k))]
    top = tuple(i + k for i in range(1, n + 1))
    return PositiveSample(bridge_matrix(top, alphas), method, {"alphas": alphas}, used)


def sample_many(
    k: int, n: int, count: int, method: str = "cauchy", seed: int | None = None
) -> list[PositiveSample]:
    """Sample ``count`` points with independent child seeds derived from ``seed``."""
    base = get_config().seed if seed is None else seed
    return [sample_positive(k, n, method, s) for s in spawn_seeds(base, count)]


def to_float_array(samples: list[PositiveSample]) -> np.ndarray:
    """Stack samples into a float array of shape ``(count, k, n)``."""
    return np.stack([to_float(s.matrix) for s in samples])
