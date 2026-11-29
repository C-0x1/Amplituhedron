"""Linear projections of high-dimensional point clouds, each carrying an explicit disclaimer.

A projection to two or three dimensions is a picture of an amplituhedron, never the object itself;
every :class:`Projection` therefore states its source and target dimensions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.types import to_exact, to_float
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.tree.mapping import chart_coordinates

__all__ = [
    "Projection",
    "apply",
    "chart_points",
    "coordinate_projection",
    "pca_projection",
    "plucker_embedding",
    "random_orthogonal_projection",
]
__features__ = ("R17",)

_DISCLAIMER = (
    "This is a {target_dim}-dimensional projection of a {source_dim}-dimensional object;"
    " it does not contain all information about it."
)


@dataclass(frozen=True, eq=False)
class Projection:
    """A linear map from ``source_dim`` to ``target_dim`` coordinates.

    Parameters
    ----------
    matrix
        Array of shape ``(target_dim, source_dim)``.
    kind
        ``"coordinate"``, ``"pca"`` or ``"random-orthogonal"``.
    source_dim, target_dim
        Dimensions of the source and of the picture.
    explained_variance
        Fraction of the variance kept (principal components only).
    disclaimer
        Always set to the standard sentence naming both dimensions.
    origin
        Point subtracted before projecting (the mean for principal components).
    """

    matrix: np.ndarray
    kind: str
    source_dim: int
    target_dim: int
    explained_variance: float | None = None
    disclaimer: str = ""
    origin: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.matrix.shape != (self.target_dim, self.source_dim):
            raise DimensionError(f"matrix must have shape ({self.target_dim}, {self.source_dim})")
        text = _DISCLAIMER.format(target_dim=self.target_dim, source_dim=self.source_dim)
        object.__setattr__(self, "disclaimer", text)


def _check_dims(source_dim: int, target_dim: int) -> None:
    if not 1 <= target_dim <= source_dim:
        raise ValidationError(f"need 1 <= target_dim <= source_dim, got {target_dim} and {source_dim}")


def coordinate_projection(source_dim: int, axes: Sequence[int]) -> Projection:
    """Keep the coordinates with the given 0-based indices.

    Examples
    --------
    >>> coordinate_projection(4, (0, 2)).disclaimer[:57]
    'This is a 2-dimensional projection of a 4-dimensional obj'
    """
    chosen = list(axes)
    _check_dims(source_dim, len(chosen))
    if len(set(chosen)) != len(chosen) or not all(0 <= a < source_dim for a in chosen):
        raise ValidationError(f"axes {chosen} are not distinct indices in 0..{source_dim - 1}")
    return Projection(np.eye(source_dim)[chosen], "coordinate", source_dim, len(chosen))


def pca_projection(points: Any, target_dim: int) -> Projection:
    """Projection onto the leading principal components of a point cloud."""
    X = np.asarray(points, dtype=float)
    X = X.reshape(len(X), -1)
    _check_dims(X.shape[1], target_dim)
    mean = X.mean(axis=0)
    _u, s, vt = np.linalg.svd(X - mean, full_matrices=True)
    total = float((s**2).sum())
    explained = 1.0 if total == 0.0 else float((s[:target_dim] ** 2).sum()) / total
    return Projection(vt[:target_dim], "pca", X.shape[1], target_dim, explained, origin=mean)


def random_orthogonal_projection(source_dim: int, target_dim: int, seed: int | None = None) -> Projection:
    """Projection onto a reproducible random subspace with orthonormal axes."""
    _check_dims(source_dim, target_dim)
    q, _r = np.linalg.qr(make_rng(seed).normal(size=(source_dim, target_dim)))
    return Projection(q.T, "random-orthogonal", source_dim, target_dim)


def apply(projection: Projection, points: Any) -> np.ndarray:
    """Project an array of points of shape ``(count, source_dim)``."""
    X = np.asarray(points, dtype=float)
    X = X.reshape(len(X), -1)
    if X.shape[1] != projection.source_dim:
        raise DimensionError(f"points have {X.shape[1]} coordinates, expected {projection.source_dim}")
    if projection.origin is not None:
        X = X - projection.origin
    return np.asarray(X @ projection.matrix.T)


def plucker_embedding(Y: Any) -> np.ndarray:
    """Unit Pluecker vector of the row space of ``Y``, with its first non-zero entry positive.

    The vector depends only on the row space, so it can serve as coordinates of a point of the
    Grassmannian for ``k > 1``.
    """
    values = list(maximal_minors(to_exact(Y)).values())
    lead = next((v for v in values if v != 0), None)
    if lead is None:
        raise ValidationError("Y does not have full rank")
    vector = np.array([float(v) for v in values]) * (1.0 if lead > 0 else -1.0)
    return np.asarray(vector / np.linalg.norm(vector))


def chart_points(Ys: Iterable[Any]) -> np.ndarray:
    """Flattened chart coordinates ``y`` of ``[Id | y]`` for each point, as a float array."""
    rows = [to_float(chart_coordinates(Y)).reshape(-1) for Y in Ys]
    return np.array(rows, dtype=float)
