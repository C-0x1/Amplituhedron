import pytest

from amplituhedron.core.configuration import override
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import (
    cells_of_dimension,
    count_all_cells,
    count_cells,
    enumerate_cells,
    euler_characteristic,
    f_vector,
)

COUNTS = {(1, 2): 3, (1, 3): 7, (1, 4): 15, (2, 4): 33, (2, 5): 131, (3, 5): 131, (2, 6): 473, (3, 6): 883}


def test_counts():
    for (k, n), c in COUNTS.items():
        assert count_cells(k, n) == c and euler_characteristic(k, n) == 1
    assert all(count_cells(1, n) == 2**n - 1 for n in range(1, 7))
    assert count_all_cells(2) == 1 + 3 + 1


def test_f_vectors():
    assert f_vector(2, 4) == [6, 12, 10, 4, 1]
    assert f_vector(2, 5) == [10, 30, 40, 30, 15, 5, 1]
    assert f_vector(3, 6) == [20, 90, 180, 215, 180, 114, 56, 21, 6, 1]
    assert cells_of_dimension(3, 6, 9) == [AffinePermutation.top_cell(3, 6)]
    assert enumerate_cells(2, 4)[0] == AffinePermutation.top_cell(2, 4)


def test_limits():
    with override(max_cells=10), pytest.raises(ValidationError):
        enumerate_cells(2, 5)
    with pytest.raises(ValidationError):
        enumerate_cells(3, 2)
