"""A logistic surrogate for amplituhedron membership that falls back to the exact test when unsure.

The exact sign-flip test in :mod:`amplituhedron.tree.membership` is cheap for small data, but a
surrogate can be useful for screening many points before the exact test is run on the uncertain
ones. :func:`membership_features` turns a point ``Y`` into signs and log-magnitudes of its
boundary brackets and of its flip sequence, all invariant under rescaling of ``Y``. The features
include the smallest orientation-normalised boundary bracket, which is positive exactly when all
of them are, so a single linear threshold on it captures the sign conditions.

:func:`train_membership_surrogate` samples points near the convex hull of the data, labels them
with the exact test, and fits a logistic regression by plain gradient descent in numpy. Its report
states the accuracy on a held-out set. :meth:`SurrogateModel.predict_with_fallback` returns the
exact answer whenever the surrogate confidence is below :data:`FALLBACK_CONFIDENCE`, so the
surrogate only ever answers when it is confident.

Examples
--------
>>> membership_features([[1, 1, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 2).value[0] in (-1, 0, 1)
True
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.special import expit

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import to_exact, to_fraction
from amplituhedron.tree.membership import boundary_brackets, flip_sequence, in_interior, membership_report
from amplituhedron.tree.sign_variation import var

__all__ = [
    "FALLBACK_CONFIDENCE",
    "SurrogateModel",
    "SurrogateReport",
    "membership_features",
    "train_membership_surrogate",
]
__features__ = ("AI55",)

FALLBACK_CONFIDENCE = 0.99
"""Below this confidence, :meth:`SurrogateModel.predict_with_fallback` uses the exact test."""

_LOG_FLOOR = -12.0
_GRID = 256
_NOISE = 0.05
_ALLOWED_M = (1, 2, 4)
_EPOCHS = 20000
_LEARNING_RATE = 0.5
_L2 = 1e-4
_MIN_SAMPLES = 20


def _log10_ratio(value: Fraction, scale: Fraction) -> float:
    ratio = abs(float(value / scale)) if scale else 0.0
    if ratio <= 0.0:
        return _LOG_FLOOR
    return max(float(np.log10(ratio)), _LOG_FLOOR)


def _sign(value: Fraction) -> float:
    return 1.0 if value > 0 else (-1.0 if value < 0 else 0.0)


def membership_features(Y: Any, Z: Any, m: int) -> Result[tuple[float, ...]]:
    """Rescaling-invariant features of ``Y`` relative to the data ``Z``.

    The features are, in order: the sign and the log-magnitude of each boundary bracket (after the
    orientation of :func:`amplituhedron.tree.membership.in_interior` is applied); the smallest
    oriented boundary bracket divided by the largest magnitude; the sign and log-magnitude of each
    flip bracket (normalised by the sign of the first flip); the number of flips in excess of
    ``k``, in absolute value; and the number of non-positive oriented boundary brackets.

    Examples
    --------
    >>> Z = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    >>> len(membership_features([[1, 2, 3]], Z, 2).value) > 0
    True
    """
    k = len(to_exact(Y))
    edges = list(boundary_brackets(Y, Z, m).values())
    flips = flip_sequence(Y, Z, m)
    orientation = 1 if not edges or edges[0] > 0 else -1
    oriented = [orientation * v for v in edges]
    edge_scale = max((abs(v) for v in edges), default=Fraction(0)) or Fraction(1)
    flip_scale = max((abs(v) for v in flips), default=Fraction(0)) or Fraction(1)
    flip_orientation = 1.0 if not flips or flips[0] > 0 else -1.0
    features: list[float] = []
    features.extend(_sign(v) for v in oriented)
    features.extend(_log10_ratio(v, edge_scale) for v in edges)
    features.append(float(min(oriented, default=Fraction(0)) / edge_scale))
    features.extend(flip_orientation * _sign(v) for v in flips)
    features.extend(_log10_ratio(v, flip_scale) for v in flips)
    features.append(float(abs(var(flips) - k)))
    features.append(float(sum(1 for v in oriented if v <= 0)))
    provenance = Provenance(
        Status.NUMERIC,
        "signs and log-magnitudes of boundary brackets and of the flip sequence",
    )
    return Result(tuple(features), provenance)


@dataclass(frozen=True)
class SurrogateReport:
    """Held-out performance of a trained surrogate.

    Attributes
    ----------
    accuracy
        Fraction of held-out points on which the surrogate agrees with the exact test.
    train_size, test_size
        Sample sizes.
    test_positives
        Held-out points that the exact test places inside.
    confident_errors
        Held-out points on which the surrogate is at least as confident as the threshold and wrong.
    fallback_rate
        Fraction of held-out points on which the surrogate is below the threshold.
    threshold
        The fallback confidence.
    status
        Always ``numeric``: the report measures a fitted function against the exact test.
    """

    accuracy: float
    train_size: int
    test_size: int
    test_positives: int
    confident_errors: int
    fallback_rate: float
    threshold: float = FALLBACK_CONFIDENCE
    status: Status = Status.NUMERIC


@dataclass(frozen=True, eq=False)
class SurrogateModel:
    """A trained membership surrogate for the data ``Z`` with the parameters ``(n, k, m)``."""

    params: tuple[int, int, int]
    Z: tuple[tuple[Fraction, ...], ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    report: SurrogateReport
    seed: int

    @property
    def status(self) -> Status:
        """The status of the surrogate's own answers (exact fallbacks carry their own status)."""
        return Status.NUMERIC

    def probability(self, Y: Any) -> float:
        """Estimated probability that ``Y`` lies inside the amplituhedron."""
        features = np.asarray(membership_features(Y, self.Z, self.params[2]).value, dtype=float)
        return float(expit(((features - self.mean) / self.scale) @ self.weights + self.bias))

    def predict_with_fallback(self, Y: Any) -> Result[bool]:
        """Answer from the surrogate when it is confident, otherwise from the exact test.

        The returned provenance is ``numeric`` for a surrogate answer and the provenance of the
        exact test for a fallback, so the status always states how the answer was obtained.
        """
        p = self.probability(Y)
        confidence = max(p, 1.0 - p)
        if confidence < FALLBACK_CONFIDENCE:
            exact = membership_report(Y, self.Z, self.params[2])
            return Result(bool(exact.value["inside"]), exact.provenance)
        provenance = Provenance(
            Status.NUMERIC,
            "logistic membership surrogate",
            details={"confidence": confidence, "probability": p},
        )
        return Result(p >= 0.5, provenance)


def _check_params(params: tuple[int, int, int], Z: Sequence[Sequence[Any]]) -> None:
    if len(params) != 3:
        raise ValidationError("params must be (n, k, m)")
    n, k, m = params
    if m not in _ALLOWED_M:
        raise ValidationError(f"sign-flip tests are available for m = 1, 2, 4, got m = {m}")
    if k < 1 or n < k + m + 1:
        raise ValidationError(f"need k >= 1 and n >= k + m + 1, got (n, k, m) = {params}")
    if len(Z) != n or any(len(row) != k + m for row in Z):
        raise ValidationError(f"Z must have {n} rows of length {k + m}")


def _grid(x: float) -> Fraction:
    return Fraction(round(x * _GRID), _GRID)


def _sample_point(
    rng: np.random.Generator, Z: Sequence[Sequence[Fraction]], k: int, m: int
) -> list[list[Fraction]]:
    """A point near the convex hull of the rows of ``Z``, exact on a dyadic grid."""
    n, width = len(Z), k + m
    numeric = np.array([[float(x) for x in row] for row in Z])
    spread = float(np.mean(np.abs(numeric))) or 1.0
    rows = []
    for _ in range(k):
        weights = rng.dirichlet(np.ones(n))
        base = weights @ numeric
        noise = rng.normal(0.0, _NOISE * spread, size=width)
        rows.append([_grid(float(base[j] + noise[j])) for j in range(width)])
    return rows


def _fit_logistic(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    weights = np.zeros(X.shape[1])
    bias = 0.0
    for _ in range(_EPOCHS):
        gradient = expit(X @ weights + bias) - y
        weights -= _LEARNING_RATE * (X.T @ gradient / len(y) + _L2 * weights)
        bias -= _LEARNING_RATE * float(gradient.mean())
    return weights, bias


def train_membership_surrogate(
    params: tuple[int, int, int],
    Z: Sequence[Sequence[Any]],
    count: int,
    seed: int = 0,
    *,
    test_fraction: float = 0.25,
) -> SurrogateModel:
    """Train a membership surrogate on ``count`` seeded samples labelled by the exact test.

    Parameters
    ----------
    params
        The triple ``(n, k, m)``; the sign-flip tests exist for ``m`` in ``1, 2, 4``.
    Z
        The ``n`` rows of the positive data matrix, each of length ``k + m``.
    count
        Number of samples; the last ``test_fraction`` of them are held out.
    seed
        Seed of the sampler, so the same seed always gives the same model.
    test_fraction
        Fraction of samples held out for the report.

    Examples
    --------
    >>> model = train_membership_surrogate((4, 1, 2), [[1, 1, 1], [1, 2, 4], [1, 3, 9], [1, 4, 16]], 40)
    >>> model.report.test_size
    10
    """
    _check_params(params, Z)
    if count < _MIN_SAMPLES:
        raise ValidationError(f"need at least {_MIN_SAMPLES} samples, got {count}")
    n, k, m = params
    Zf = tuple(tuple(to_fraction(x) for x in row) for row in Z)
    rng = make_rng(seed)
    features, labels = [], []
    for _ in range(count):
        Y = _sample_point(rng, Zf, k, m)
        features.append(membership_features(Y, Zf, m).value)
        labels.append(1.0 if in_interior(Y, Zf, m) else 0.0)
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    split = count - max(1, round(count * test_fraction))
    X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]
    if len(set(y_tr.tolist())) < 2:
        raise ValidationError("the training sample has one class; increase count or change seed")
    mean = X_tr.mean(axis=0)
    scale = X_tr.std(axis=0)
    scale[scale == 0] = 1.0
    weights, bias = _fit_logistic((X_tr - mean) / scale, y_tr)
    probability = expit(((X_te - mean) / scale) @ weights + bias)
    predicted = (probability >= 0.5).astype(float)
    confidence = np.maximum(probability, 1.0 - probability)
    confident = confidence >= FALLBACK_CONFIDENCE
    report = SurrogateReport(
        accuracy=float(np.mean(predicted == y_te)),
        train_size=split,
        test_size=count - split,
        test_positives=int(y_te.sum()),
        confident_errors=int(np.sum(confident & (predicted != y_te))),
        fallback_rate=float(np.mean(~confident)),
    )
    return SurrogateModel(
        params=(n, k, m),
        Z=Zf,
        mean=mean,
        scale=scale,
        weights=weights,
        bias=bias,
        report=report,
        seed=seed,
    )
