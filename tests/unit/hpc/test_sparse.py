import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.hpc.sparse import (
    betti_numbers_mod2,
    boundary_matrix,
    boundary_squared_is_zero,
    incidence_density,
)


@pytest.mark.parametrize(("k", "n"), [(2, 4), (2, 5)])
def test_boundary_of_boundary_vanishes_mod_two(k, n):
    assert boundary_squared_is_zero(k, n)


def test_betti_numbers_show_a_contractible_ball():
    assert betti_numbers_mod2(2, 4) == [1, 0, 0, 0, 0]
    assert betti_numbers_mod2(2, 5) == [1, 0, 0, 0, 0, 0, 0]


def test_boundary_matrix_shape_and_entries():
    B = boundary_matrix(2, 4, 4)
    assert B.shape == (4, 1)
    dense = B.toarray()
    assert set(np.unique(dense)).issubset({0, 1})
    assert dense.sum() == 4


def test_incidence_density_and_validation():
    assert 0 < incidence_density(2, 4) < 1
    with pytest.raises(ValidationError):
        boundary_matrix(3, 3, 1)
