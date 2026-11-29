import numpy as np
import pytest

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.grassmannian.matrices import (
    as_point,
    canonical_form,
    columns,
    coordinate_subspace,
    direct_sum,
    pivot_set,
    random_point,
    same_point,
)

C = [[1, 0, -1, -2], [0, 1, 3, 4]]


def test_pivots_and_equivalence():
    assert pivot_set(C) == (1, 2)
    G = [[2, 1], [1, 1]]
    GC = [[sum(G[i][t] * C[t][j] for t in range(2)) for j in range(4)] for i in range(2)]
    assert same_point(C, GC) and canonical_form(GC) == canonical_form(C)
    assert not same_point(C, [[1, 0, 0, 0], [0, 1, 0, 0]])
    assert pivot_set([[0, 1, 2], [0, 0, 1]]) == (2, 3)


def test_degenerate():
    with pytest.raises(DegeneracyError):
        as_point([[1, 2, 3], [2, 4, 6]])
    with pytest.raises(DimensionError):
        as_point([[1], [2]])


def test_constructors():
    assert coordinate_subspace((2, 4), 4) == [[0, 1, 0, 0], [0, 0, 0, 1]]
    assert columns(C, (4, 1)) == [[-2, 1], [4, 0]]
    assert direct_sum([[1, 2]], [[3]]) == [[1, 2, 0], [0, 0, 3]]
    a = random_point(3, 6, np.random.default_rng(4))
    assert a == random_point(3, 6, np.random.default_rng(4)) and len(as_point(a)) == 3
