from math import comb

import numpy as np
import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.rng import random_positive_fraction
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.image_dimension import cell_image_dimension
from amplituhedron.tree.m2_cells import (
    in_kermit_cell,
    kermit_affine,
    kermit_cells,
    kermit_coordinates,
    kermit_matrix,
)
from amplituhedron.tree.mapping import amplituhedron_map
from amplituhedron.tree.membership import in_interior


def test_cells():
    assert len(kermit_cells(6, 2)) == 6 and kermit_cells(5, 2) == [(2, 3), (2, 4), (3, 4)]
    assert all(len(kermit_cells(n, k)) == comb(n - 2, k) for n in range(4, 9) for k in range(1, n - 2))
    assert kermit_matrix((2, 3), 5, [2, 3], [5, 7]) == [[1, 2, 5, 0, 0], [-1, 0, 3, 7, 0]]
    for bad in [(1, 3), (3, 2), (2, 5), (2, 2)]:
        with pytest.raises(ValidationError):
            kermit_matrix(bad, 5, [1, 1], [1, 1])
    with pytest.raises(ValidationError):
        kermit_matrix((2, 3), 5, [1], [1, 1])


@pytest.mark.parametrize("n,k", [(6, 2), (7, 3)])
def test_coordinates_invert_the_parameterisation(n, k):
    rng = np.random.default_rng(n + k)
    for Z in (moment_curve_data(range(1, n + 1), k + 2), random_positive_data(n, k + 2, seed=n)):
        for cell in kermit_cells(n, k):
            xs = [random_positive_fraction(rng) for _ in range(k)]
            ys = [random_positive_fraction(rng) for _ in range(k)]
            C = kermit_matrix(cell, n, xs, ys)
            assert min(maximal_minors(C).values()) >= 0
            Y = amplituhedron_map(C, Z)
            assert kermit_coordinates(Y, Z, cell) == (xs, ys)
            assert in_kermit_cell(Y, Z, cell) and in_interior(Y, Z, 2)
            assert [c for c in kermit_cells(n, k) if in_kermit_cell(Y, Z, c)] == [cell]


def test_cells_are_full_dimensional_positroid_cells():
    Z = moment_curve_data(range(1, 7), 4)
    cells = [kermit_affine(cell, 6) for cell in kermit_cells(6, 2)]
    assert len(set(cells)) == 6 and all(f.dimension() == 4 for f in cells)
    assert all(cell_image_dimension(f, Z, 2) == 4 for f in cells)


def test_degenerate_points():
    Z = moment_curve_data(range(1, 7), 4)
    Y = [Z[1], Z[2]]
    with pytest.raises(DegeneracyError):
        kermit_coordinates(Y, Z, (2, 4))
    assert not in_kermit_cell(Y, Z, (2, 4))
    negative = amplituhedron_map(kermit_matrix((2, 4), 6, [1, -1], [1, 1]), Z)
    assert not in_kermit_cell(negative, Z, (2, 4))
