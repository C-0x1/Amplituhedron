"""Reproducible point clouds inside amplituhedra."""

from __future__ import annotations

from typing import Any

import numpy as np

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import DimensionError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.rng import spawn_seeds
from amplituhedron.core.types import ExactMatrix, to_exact, to_float
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.positroids.affine import as_affine
from amplituhedron.positroids.charts import CellChart
from amplituhedron.tree.mapping import map_many
from amplituhedron.tree.projections import chart_points

__all__ = ["boundary_samples", "cloud_summary", "sample_images"]
__features__ = ("C2",)


def _bundle(exact_C: list[ExactMatrix], B: ExactMatrix, seeds: list[int], method: str) -> dict[str, Any]:
    exact_Y = map_many(exact_C, B)
    return {
        "C": np.stack([to_float(C) for C in exact_C]),
        "Y": np.stack([to_float(Y) for Y in exact_Y]),
        "coords": chart_points(exact_Y),
        "seeds": seeds,
        "method": method,
        "exact_C": exact_C,
        "exact_Y": exact_Y,
    }


def sample_images(
    params: AmplituhedronParams, Z: Any, count: int, seed: int | None = None, method: str = "cauchy"
) -> dict[str, Any]:
    """Images ``Y = C Z`` of ``count`` sampled totally positive matrices.

    Returns float arrays ``C`` (count, k, n), ``Y`` (count, k, k + m) and ``coords`` (chart
    coordinates, count x km), the per-sample ``seeds``, and the exact matrices ``exact_C`` and
    ``exact_Y``.
    """
    B = to_exact(Z)
    if (len(B), len(B[0])) != (params.n, params.ambient_dim):
        raise DimensionError(f"Z must be {params.n} x {params.ambient_dim}, got {len(B)} x {len(B[0])}")
    samples = sample_many(params.k, params.n, count, method, seed)
    return _bundle([s.matrix for s in samples], B, [s.seed for s in samples], method)


def boundary_samples(f: Any, Z: Any, count: int, seed: int | None = None) -> dict[str, Any]:
    """Images of ``count`` random points of a positroid cell, in the format of :func:`sample_images`."""
    cell = as_affine(f)
    B = to_exact(Z)
    if len(B) != cell.n:
        raise DimensionError(f"Z must have {cell.n} rows, got {len(B)}")
    seeds = spawn_seeds(get_config().seed if seed is None else seed, count)
    chart = CellChart(cell)
    return _bundle([chart.sample(s) for s in seeds], B, seeds, "bridge-chart")


def cloud_summary(coords: Any) -> dict[str, Any]:
    """Mean, covariance spectrum (descending) and bounding box of a point cloud."""
    X = np.asarray(coords, dtype=float)
    X = X.reshape(len(X), -1)
    centred = X - X.mean(axis=0)
    spectrum = np.linalg.svd(centred, compute_uv=False) ** 2 / max(len(X) - 1, 1)
    top = float(spectrum[0]) if len(spectrum) else 0.0
    return {
        "count": int(X.shape[0]),
        "dimension": int(X.shape[1]),
        "mean": X.mean(axis=0),
        "spectrum": spectrum,
        "effective_dimension": int((spectrum > 1e-12 * top).sum()) if top > 0 else 0,
        "bounding_box": (X.min(axis=0), X.max(axis=0)),
    }
