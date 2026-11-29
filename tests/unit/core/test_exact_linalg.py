from fractions import Fraction

import numpy as np
import pytest

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.core.exact_linalg import (
    det,
    det_bareiss,
    identity,
    inverse,
    matmul,
    nullspace,
    rank,
    rref,
    solve,
)


def test_det():
    assert det([[1, 2], [3, 4]]) == -2
    assert det([[1, 2], [2, 4]]) == 0
    assert det([[0, 1], [1, 0]]) == -1
    with pytest.raises(DimensionError):
        det([[1, 2, 3], [4, 5, 6]])


def test_det_matches_bareiss():
    rng = np.random.default_rng(0)
    for _ in range(20):
        M = rng.integers(-5, 6, size=(4, 4)).tolist()
        assert det(M) == det_bareiss(M)
    assert det_bareiss([[0, 1], [1, 0]]) == -1 and det_bareiss([[0, 0], [0, 1]]) == 0


def test_rank_rref_nullspace():
    assert rank([[1, 2, 3], [2, 4, 6]]) == 1
    assert rref([[0, 1, 2], [0, 2, 5]])[1] == [1, 2]
    M = [[1, 2, 3, 4], [2, 4, 6, 9]]
    basis = nullspace(M)
    assert len(basis) == 4 - rank(M)
    for v in basis:
        assert all(sum(a * b for a, b in zip(row, v)) == 0 for row in M)


def test_inverse_solve():
    M = [[2, 1], [5, 3]]
    assert matmul(M, inverse(M)) == identity(2)
    assert solve(M, [3, 8]) == [Fraction(1), Fraction(1)]
    with pytest.raises(DegeneracyError):
        inverse([[1, 2], [2, 4]])
    with pytest.raises(DegeneracyError):
        solve([[1, 2], [2, 4]], [1, 2])
    with pytest.raises(DimensionError):
        matmul([[1, 2]], [[1, 2]])
