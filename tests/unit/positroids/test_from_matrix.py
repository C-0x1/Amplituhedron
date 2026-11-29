import numpy as np
import pytest

from amplituhedron.core.errors import PositivityError
from amplituhedron.core.exact_linalg import rank
from amplituhedron.grassmannian.matrices import random_point
from amplituhedron.positroids.from_matrix import (
    affine_from_matrix,
    affine_via_necklace,
    cell_of,
    cyclic_rank_matrix,
)


def test_examples():
    assert affine_from_matrix([[1, 0, -1, -2], [0, 1, 3, 4]]).values == (3, 4, 5, 6)
    assert affine_from_matrix([[1, 1, 0, 0], [0, 0, 1, 1]]).values == (2, 5, 4, 7)
    assert affine_from_matrix([[1, 0, 0, 2, 0], [0, 1, 0, 3, 0]]).values == (4, 6, 3, 7, 5)
    assert cell_of([[1, 1, 0, 0], [0, 0, 1, 1]]).values == (2, 5, 4, 7)


def test_routes_agree():
    rng = np.random.default_rng(6)
    for k, n in [(2, 5), (3, 6)]:
        for _ in range(10):
            M = random_point(k, n, rng)
            assert affine_from_matrix(M) == affine_via_necklace(M)
            sparse = [[x if abs(x) > 4 else 0 for x in row] for row in M]
            if rank(sparse) == k:
                assert affine_from_matrix(sparse) == affine_via_necklace(sparse)


def test_errors_and_ranks():
    with pytest.raises(PositivityError):
        cell_of([[1, 0, 1, 0], [0, 1, 0, 1]])
    ranks = cyclic_rank_matrix([[1, 1, 0, 0], [0, 0, 1, 1]])
    assert ranks[(1, 2)] == 1 and ranks[(2, 3)] == 2 and ranks[(4, 5)] == 2 and len(ranks) == 16
