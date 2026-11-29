"""Ridge regression that estimates how close a positive point lies to the next boundary stratum.

A point of the totally positive Grassmannian has all of its maximal minors positive. The boundary
distance of :mod:`amplituhedron.grassmannian.boundary_detector` is the smallest of the scaled
minors, so it tends to zero as the point approaches a boundary. Both the features and the target
are taken on a logarithmic scale, which keeps the regression well conditioned when the minors
span many orders of magnitude. The regressor is a ridge regression in numpy, and its report gives
the coefficient of determination on a held-out part of the sample.

The regressor is an estimator. It never replaces :func:`boundary_distance`, which remains the
exact computation of the same quantity from the matrix.

Examples
--------
>>> dataset = boundary_proximity_dataset(2, 5, 20, seed=1)
>>> dataset.features.shape
(20, 10)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import spawn_seeds
from amplituhedron.core.status import Status
from amplituhedron.core.types import Subset
from amplituhedron.grassmannian.boundary_detector import boundary_distance, scaled_minors
from amplituhedron.grassmannian.sampling import sample_positive

__all__ = [
    "ProximityDataset",
    "ProximityModel",
    "boundary_proximity_dataset",
    "fit_proximity_regressor",
    "r2_score",
]
__features__ = ("AI56",)

_MIN_COUNT = 10


@dataclass(frozen=True, eq=False)
class ProximityDataset:
    """Log-scaled minors of sampled positive points together with their log boundary distances.

    Attributes
    ----------
    k, n
        The Grassmannian ``Gr(k, n)`` that was sampled.
    subsets
        The maximal-minor labels, in the order of the feature columns.
    features
        Array of shape ``(count, binomial(n, k))``: base-10 logarithms of the scaled minors.
    target
        Base-10 logarithms of the boundary distances.
    method, seed
        The sampling law and the seed that produced the sample.
    status
        Always ``numeric``.
    """

    k: int
    n: int
    subsets: tuple[Subset, ...]
    features: np.ndarray
    target: np.ndarray
    method: str
    seed: int
    status: Status = Status.NUMERIC


@dataclass(frozen=True, eq=False)
class ProximityModel:
    """A fitted ridge regressor from log-scaled minors to the log boundary distance.

    Attributes
    ----------
    subsets
        The minor labels the coefficients refer to.
    mean, scale
        Feature standardisation estimated on the training part.
    coefficients, intercept
        Ridge coefficients on the standardised features and the unpenalised intercept.
    alpha
        Ridge penalty.
    train_r2, test_r2
        Coefficients of determination on the training and held-out parts (``test_r2`` is ``None``
        when there is no held-out part).
    status
        Always ``numeric``.
    """

    subsets: tuple[Subset, ...]
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    alpha: float
    train_r2: float
    test_r2: float | None
    status: Status = Status.NUMERIC

    def predict_log10(self, C: Any) -> float:
        """Estimated base-10 logarithm of the boundary distance of the matrix ``C``."""
        scaled = scaled_minors(C)
        features = np.array([np.log10(float(scaled[I])) for I in self.subsets])
        return float(((features - self.mean) / self.scale) @ self.coefficients + self.intercept)


def r2_score(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """The coefficient of determination ``1 - SS_res / SS_tot``.

    A constant target with a perfect prediction scores ``1.0``; a constant target with any error
    scores ``0.0``.

    Examples
    --------
    >>> r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    1.0
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape or truth.size == 0:
        raise ValidationError("y_true and y_pred must be non-empty arrays of the same shape")
    residual = float(np.sum((truth - pred) ** 2))
    total = float(np.sum((truth - truth.mean()) ** 2))
    if total == 0.0:
        return 1.0 if residual == 0.0 else 0.0
    return 1.0 - residual / total


def boundary_proximity_dataset(
    k: int, n: int, count: int, seed: int = 0, *, method: str = "cauchy"
) -> ProximityDataset:
    """Sample ``count`` totally positive points of ``Gr(k, n)`` and record their proximity data.

    Each point gets its own seed derived from ``seed``, so the dataset is reproducible and the
    points are independent of one another.

    Parameters
    ----------
    k, n
        The Grassmannian, with ``0 < k < n``.
    count
        Number of points, at least ten.
    seed
        Master seed.
    method
        Sampling law of :func:`amplituhedron.grassmannian.sampling.sample_positive`.
    """
    if not 0 < k < n:
        raise ValidationError(f"need 0 < k < n, got k={k}, n={n}")
    if count < _MIN_COUNT:
        raise ValidationError(f"need at least {_MIN_COUNT} points, got {count}")
    subsets: tuple[Subset, ...] | None = None
    rows: list[list[float]] = []
    targets: list[float] = []
    for child in spawn_seeds(seed, count):
        C = sample_positive(k, n, method=method, seed=child).matrix
        scaled = scaled_minors(C)
        if subsets is None:
            subsets = tuple(sorted(scaled))
        values = [float(scaled[I]) for I in subsets]
        distance = float(boundary_distance(C))
        if min(values) <= 0.0 or distance <= 0.0:  # pragma: no cover - positive samples
            raise ValidationError("a sampled point has a vanishing minor; this should not happen")
        rows.append([float(np.log10(v)) for v in values])
        targets.append(float(np.log10(distance)))
    assert subsets is not None
    return ProximityDataset(
        k=k,
        n=n,
        subsets=subsets,
        features=np.asarray(rows),
        target=np.asarray(targets),
        method=method,
        seed=seed,
    )


def fit_proximity_regressor(
    dataset: ProximityDataset, alpha: float = 1e-6, *, train_fraction: float = 0.75
) -> ProximityModel:
    """Fit a ridge regression on the first ``train_fraction`` of the dataset and score the rest.

    Parameters
    ----------
    dataset
        The output of :func:`boundary_proximity_dataset`.
    alpha
        Ridge penalty on the standardised coefficients; the intercept is not penalised.
    train_fraction
        Fraction of the points used for fitting.
    """
    if alpha < 0:
        raise ValidationError(f"alpha must be non-negative, got {alpha}")
    N = len(dataset.target)
    split = int(N * train_fraction)
    if split < 2 or N - split < 2:
        raise ValidationError("the dataset is too small for a train and held-out split")
    X_tr, y_tr = dataset.features[:split], dataset.target[:split]
    X_te, y_te = dataset.features[split:], dataset.target[split:]
    mean = X_tr.mean(axis=0)
    scale = X_tr.std(axis=0)
    scale[scale == 0] = 1.0
    Xs = (X_tr - mean) / scale
    design = np.column_stack([np.ones(len(Xs)), Xs])
    penalty = np.diag([0.0, *([alpha] * Xs.shape[1])])
    solution = np.linalg.solve(design.T @ design + penalty, design.T @ y_tr)
    intercept, coefficients = float(solution[0]), solution[1:]
    train_pred = design @ solution
    test_pred = ((X_te - mean) / scale) @ coefficients + intercept
    return ProximityModel(
        subsets=dataset.subsets,
        mean=mean,
        scale=scale,
        coefficients=coefficients,
        intercept=intercept,
        alpha=alpha,
        train_r2=r2_score(y_tr, train_pred),
        test_r2=r2_score(y_te, test_pred),
    )
