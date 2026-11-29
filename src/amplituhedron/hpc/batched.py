"""Vectorised maximal minors and brackets: one numpy call for every minor of a batch of matrices."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.types import to_float

__all__ = [
    "brackets_batch",
    "chunked",
    "is_positive_batch",
    "minors_batch",
    "minors_float",
]


def _column_selections(n: int, k: int) -> np.ndarray:
    return np.array(list(combinations(range(n), k)), dtype=np.intp).reshape(-1, k)


def minors_float(C: Any) -> np.ndarray:
    """All maximal minors of a ``k x n`` matrix in lexicographic column order, from one batched determinant.

    Examples
    --------
    >>> minors_float([[1, 0, 1], [0, 1, 2]]).round(12).tolist()
    [1.0, 2.0, -1.0]
    """
    A = to_float(C)
    k, n = A.shape
    if k > n or k == 0:
        raise DimensionError(f"need a k x n matrix with 1 <= k <= n, got {k} x {n}")
    idx = _column_selections(n, k)
    blocks = np.transpose(A[:, idx], (1, 0, 2))
    return np.linalg.det(blocks)


def minors_batch(Cs: Any) -> np.ndarray:
    """Maximal minors of ``N`` matrices of shape ``(N, k, n)``, as an array of shape ``(N, C(n, k))``.

    Examples
    --------
    >>> minors_batch(np.ones((3, 2, 4))).shape
    (3, 6)
    """
    stack = np.asarray(Cs, dtype=float)
    if stack.ndim != 3:
        raise DimensionError(f"need an array of shape (N, k, n), got {stack.shape}")
    _, k, n = stack.shape
    if k > n or k == 0:
        raise DimensionError(f"need 1 <= k <= n, got k={k}, n={n}")
    idx = _column_selections(n, k)
    blocks = np.transpose(stack[:, :, idx], (0, 2, 1, 3))
    return np.linalg.det(blocks)


def brackets_batch(Ys: Any, Z: Any, label_sets: Sequence[Sequence[int]]) -> np.ndarray:
    """Brackets ``<Y, Z_a, Z_b, ...>`` for a batch of ``r x m`` matrices ``Ys``, one column per label set.

    Each bracket is the determinant of the ``m x m`` matrix whose first ``r`` rows are the rows of
    ``Y`` and whose remaining rows are the rows of ``Z`` with the labels of the set (1-based).

    Examples
    --------
    >>> Ys = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    >>> Z = np.eye(3)
    >>> brackets_batch(Ys, Z, [(3,)]).round(12).tolist()
    [[1.0]]
    """
    Y_stack = np.asarray(Ys, dtype=float)
    if Y_stack.ndim != 3:
        raise DimensionError(f"need an array of shape (N, r, m), got {Y_stack.shape}")
    _, r, m = Y_stack.shape
    Z_rows = to_float(Z)
    if Z_rows.shape[1] != m:
        raise DimensionError("Z must have as many columns as Y")
    out = np.zeros((Y_stack.shape[0], len(label_sets)))
    for column, labels in enumerate(label_sets):
        if len(labels) != m - r:
            raise ValidationError(f"a label set must have {m - r} labels, got {tuple(labels)}")
        rows = Z_rows[[label - 1 for label in labels]]
        for index in range(Y_stack.shape[0]):
            out[index, column] = np.linalg.det(np.vstack([Y_stack[index], rows]))
    return out


def is_positive_batch(Cs: Any, tol: float = 0.0) -> np.ndarray:
    """For each matrix of a stack, whether all of its maximal minors exceed ``tol``.

    Examples
    --------
    >>> is_positive_batch(np.array([[[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, -1.0]]])).tolist()
    [True, False]
    """
    return np.all(minors_batch(Cs) > tol, axis=1)


def chunked(iterable: Iterable[Any], size: int) -> Iterator[list[Any]]:
    """Consecutive lists of at most ``size`` items from an iterable.

    Examples
    --------
    >>> list(chunked(range(5), 2))
    [[0, 1], [2, 3], [4]]
    """
    if size < 1:
        raise ValidationError("the chunk size must be at least 1")
    chunk: list[Any] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
