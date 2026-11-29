"""Outlier detection for sweep records: robust z-scores, with an optional isolation forest.

:func:`robust_z_scores` scores each value by its distance from the median, in units of the median
absolute deviation (MAD), scaled so that the score is comparable to a standard z-score for normal
data. When the MAD is zero, which happens when more than half of the values are equal, the mean
absolute deviation is used instead, as recommended by Iglewicz and Hoaglin. A value is flagged
when its score exceeds the threshold in absolute value.

:func:`flag_anomalies` applies the same rule to one numeric field of a list of records, such as
the timing or the condition number of each run of a sweep. Records whose field is missing or not
numeric are skipped and listed, not silently dropped. With ``method="isolation_forest"`` the
scores come from scikit-learn's isolation forest instead; that method needs the optional
``ml`` extra.

Examples
--------
>>> robust_z_scores([1, 1, 1, 1, 50]).value[4] > 3.5
True
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from amplituhedron.core.errors import ValidationError, require
from amplituhedron.core.status import Provenance, Result, Status

__all__ = ["flag_anomalies", "robust_z_scores"]
__features__ = ("AI57",)

MAD_CONSISTENCY = 0.6745
"""Scales the MAD so that it estimates the standard deviation of normal data."""

MEAN_ABS_CONSISTENCY = 1.2533
"""Scales the mean absolute deviation to the standard deviation of normal data."""

DEFAULT_THRESHOLD = 3.5
_METHODS = ("robust", "isolation_forest")
_MIN_VALUES = 3


def robust_z_scores(values: Sequence[float]) -> Result[list[float]]:
    """Robust z-scores of ``values`` (median and median absolute deviation).

    Examples
    --------
    >>> [round(z, 2) for z in robust_z_scores([1, 2, 3]).value]
    [-0.67, 0.0, 0.67]
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValidationError("values must be a non-empty sequence of finite numbers")
    median = float(np.median(x))
    deviations = np.abs(x - median)
    mad = float(np.median(deviations))
    if mad > 0:
        scores = MAD_CONSISTENCY * (x - median) / mad
        rule = "median absolute deviation"
    else:
        mean_deviation = float(np.mean(deviations))
        if mean_deviation > 0:
            scores = (x - median) / (MEAN_ABS_CONSISTENCY * mean_deviation)
            rule = "mean absolute deviation (the median absolute deviation is zero)"
        else:
            scores = np.zeros_like(x)
            rule = "constant values"
    provenance = Provenance(Status.NUMERIC, rule, details={"median": median, "mad": mad})
    return Result([float(s) for s in scores], provenance)


def _numeric(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and bool(np.isfinite(float(value)))


def _isolation_forest(values: Sequence[float], seed: int) -> tuple[list[float], list[bool]]:
    """Scores (higher is more anomalous) and labels from scikit-learn's isolation forest."""
    require("sklearn", "ml")
    from sklearn.ensemble import IsolationForest

    X = np.asarray(values, dtype=float).reshape(-1, 1)
    forest = IsolationForest(random_state=seed, contamination="auto").fit(X)
    scores = [float(s) for s in -forest.score_samples(X)]
    labels = [bool(label == -1) for label in forest.predict(X)]
    return scores, labels


def flag_anomalies(
    records: Sequence[Mapping[str, Any]],
    key: str,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    method: str = "robust",
    seed: int = 0,
) -> Result[dict[str, Any]]:
    """Flag the records whose numeric field ``key`` is an outlier.

    Parameters
    ----------
    records
        Mappings, such as the rows of a sweep report.
    key
        The numeric field to examine.
    threshold
        Absolute robust z-score above which a value is flagged (only for ``method="robust"``).
    method
        ``"robust"`` (the default, always available) or ``"isolation_forest"`` (needs scikit-learn).
    seed
        Random state of the isolation forest.

    Returns
    -------
    Result
        A dictionary with ``flagged`` (the outliers, each with its record index, value and score),
        ``scores`` (the score of every usable record), ``indices`` (the record index of each score),
        ``skipped`` (indices whose field was missing or not numeric), ``method`` and ``threshold``.

    Examples
    --------
    >>> rows = [{"seconds": s} for s in (1.0, 1.1, 0.9, 1.0, 40.0)]
    >>> [item["index"] for item in flag_anomalies(rows, "seconds").value["flagged"]]
    [4]
    """
    if method not in _METHODS:
        raise ValidationError(f"method must be one of {_METHODS}, got {method!r}")
    indices: list[int] = []
    values: list[float] = []
    skipped: list[int] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValidationError(f"record {index} is not a mapping")
        value: Any = record.get(key)
        if _numeric(value):
            indices.append(index)
            values.append(float(value))
        else:
            skipped.append(index)
    if len(values) < _MIN_VALUES:
        raise ValidationError(f"need at least {_MIN_VALUES} numeric values for {key!r}, got {len(values)}")
    if method == "robust":
        scores = robust_z_scores(values).value
        flags = [abs(s) > threshold for s in scores]
        used_threshold: float | None = threshold
    else:
        scores, flags = _isolation_forest(values, seed)
        used_threshold = None
    flagged = [
        {"index": indices[i], "value": values[i], "score": scores[i]} for i, flag in enumerate(flags) if flag
    ]
    provenance = Provenance(
        Status.NUMERIC,
        f"{method} outlier rule on {key!r}",
        details={"usable": len(values), "skipped": len(skipped)},
    )
    report: dict[str, Any] = {
        "flagged": flagged,
        "scores": scores,
        "indices": indices,
        "skipped": skipped,
        "method": method,
        "threshold": used_threshold,
    }
    return Result(report, provenance)
