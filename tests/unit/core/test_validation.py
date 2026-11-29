import pytest

from amplituhedron.core.errors import DegeneracyError, DimensionError, ValidationError
from amplituhedron.core.validation import (
    check_full_rank,
    check_labels,
    check_matrix,
    check_positive_int,
    check_subset,
)


def test_check_subset():
    assert check_subset((3, 1), 4) == (1, 3)
    for bad in [(1, 1), (0, 2), (1, 5)]:
        with pytest.raises(ValidationError):
            check_subset(bad, 4)
    with pytest.raises(ValidationError):
        check_subset((1, 2), 4, size=3)


def test_matrix_checks():
    assert check_matrix([[1, 2]], rows=1, cols=2) == [[1, 2]]
    with pytest.raises(DimensionError):
        check_matrix([[1, 2]], rows=2)
    with pytest.raises(DimensionError):
        check_matrix([[1, 2]], cols=3)
    assert check_full_rank([[1, 0], [0, 1]])
    with pytest.raises(DegeneracyError):
        check_full_rank([[1, 2], [2, 4]])


def test_scalars():
    assert check_positive_int(3, "n") == 3 and check_labels([2, 1], 2) == (2, 1)
    for bad in (0, True, 1.5):
        with pytest.raises(ValidationError):
            check_positive_int(bad, "n")
