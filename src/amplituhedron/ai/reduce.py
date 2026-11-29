"""Dimensionality reduction for looking at positive data, with a disclosure attached to every picture.

:func:`pca` projects points onto their leading principal components. :func:`explained_variance`
reports how much of the total variance each component carries. :func:`embed_2d` gives a
two-dimensional picture with either PCA or t-SNE; t-SNE needs the optional ``ml`` extra.

Every projection is a :class:`Projection`, and it carries :data:`DISCLAIMER`. A picture helps a
person look for structure, but distances, clusters and gaps in a projected view do not certify
positivity, boundary membership or a dimension count. Those questions have exact answers
elsewhere in the laboratory, and the projection never replaces them.

Examples
--------
>>> points = [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]
>>> round(sum(explained_variance(points).value), 12)
1.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError, require
from amplituhedron.core.status import Provenance, Result, Status

__all__ = ["DISCLAIMER", "Projection", "embed_2d", "explained_variance", "pca"]
__features__ = ("AI58",)

DISCLAIMER = (
    "A projection is a picture of the data, not evidence about it. Distances, clusters and gaps in a"
    " projected view do not certify positivity, boundary membership or a dimension count; use the"
    " exact tests of the laboratory for those questions."
)

_TSNE_MIN_POINTS = 5


@dataclass(frozen=True, eq=False)
class Projection:
    """Coordinates of points in a low-dimensional picture, with its method and its disclaimer.

    Attributes
    ----------
    coordinates
        Array of shape ``(points, dim)``.
    method
        ``"pca"`` or ``"tsne"``.
    explained_variance_ratio
        Fraction of the total variance carried by each retained component (empty for t-SNE, which
        has no such decomposition).
    disclaimer
        :data:`DISCLAIMER`, carried so that every consumer of the picture can read it.
    status
        Always ``numeric``.
    """

    coordinates: np.ndarray
    method: str
    explained_variance_ratio: tuple[float, ...]
    disclaimer: str = DISCLAIMER
    status: Status = Status.NUMERIC

    @property
    def retained_variance(self) -> float | None:
        """Total variance fraction kept by the retained components, or ``None`` for t-SNE."""
        if not self.explained_variance_ratio:
            return None
        return float(sum(self.explained_variance_ratio))


def _matrix(points: Any) -> np.ndarray:
    X = np.asarray(points, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValidationError("points must be a two-dimensional array with at least two rows")
    if not np.all(np.isfinite(X)):
        raise ValidationError("points must be finite")
    return X


def _spectrum(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centred = X - X.mean(axis=0)
    _, singular, components = np.linalg.svd(centred, full_matrices=False)
    variance = singular**2
    total = float(variance.sum())
    if total == 0.0:
        raise ValidationError("the points have no variance, so no projection is informative")
    return centred, variance / total, components


def explained_variance(points: Any) -> Result[list[float]]:
    """Fraction of the total variance carried by each principal component; the fractions sum to one.

    Examples
    --------
    >>> explained_variance([[0.0, 0.0], [10.0, 0.0], [0.0, 1.0]]).value[0] > 0.9
    True
    """
    X = _matrix(points)
    _, ratios, _ = _spectrum(X)
    provenance = Provenance(Status.NUMERIC, "principal components of the centred data")
    return Result([float(r) for r in ratios], provenance)


def pca(points: Any, dim: int) -> Projection:
    """Project the points onto their first ``dim`` principal components.

    Examples
    --------
    >>> pca([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]], 1).coordinates.shape
    (3, 1)
    """
    X = _matrix(points)
    available = min(X.shape)
    if not 1 <= dim <= available:
        raise ValidationError(f"dim must be between 1 and {available}, got {dim}")
    centred, ratios, components = _spectrum(X)
    coordinates = centred @ components[:dim].T
    return Projection(
        coordinates=coordinates,
        method="pca",
        explained_variance_ratio=tuple(float(r) for r in ratios[:dim]),
    )


def embed_2d(points: Any, method: str = "pca", seed: int = 0) -> Projection:
    """A two-dimensional picture of the points by PCA, or by t-SNE when scikit-learn is installed.

    Parameters
    ----------
    points
        Array-like of shape ``(points, features)``.
    method
        ``"pca"`` (always available) or ``"tsne"`` (needs the optional ``ml`` extra).
    seed
        Random state of t-SNE; PCA is deterministic.

    Examples
    --------
    >>> embed_2d([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 7.0]]).coordinates.shape
    (4, 2)
    """
    if method == "pca":
        return pca(points, 2)
    if method != "tsne":
        raise ValidationError(f"method must be 'pca' or 'tsne', got {method!r}")
    X = _matrix(points)
    if X.shape[0] < _TSNE_MIN_POINTS:
        raise ValidationError(f"t-SNE needs at least {_TSNE_MIN_POINTS} points, got {X.shape[0]}")
    require("sklearn", "ml")
    from sklearn.manifold import TSNE

    perplexity = min(30.0, max(2.0, (X.shape[0] - 1) / 3))
    model = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed, learning_rate="auto")
    coordinates = np.asarray(model.fit_transform(X - X.mean(axis=0)), dtype=float)
    return Projection(coordinates=coordinates, method="tsne", explained_variance_ratio=())
