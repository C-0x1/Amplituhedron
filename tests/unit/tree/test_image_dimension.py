import pytest

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.image_dimension import (
    cell_image_dimension,
    cells_by_image_dimension,
    generic_fiber_dimension,
    is_full_dimensional,
)

Z5 = moment_curve_data(range(1, 6), 4)


def test_top_cell_of_25():
    top = (3, 4, 5, 6, 7)
    assert cell_image_dimension(top, Z5, 2) == 4 and is_full_dimensional(top, Z5, 2)
    assert generic_fiber_dimension(top, Z5, 2) == 2
    assert cell_image_dimension(top, random_positive_data(5, 4, seed=8), 2) == 4
    assert cell_image_dimension((6, 7, 3, 4, 5), Z5, 2) == 0


def test_square_data_is_an_isomorphism():
    Z4 = random_positive_data(4, 4, seed=2)
    for f in enumerate_cells(2, 4):
        assert cell_image_dimension(f, Z4, 2) == f.dimension()
    groups = cells_by_image_dimension(2, 4, Z4, 2)
    assert [len(groups[d]) for d in range(5)] == [6, 12, 10, 4, 1]


def test_image_dimension_never_exceeds_bounds():
    groups = cells_by_image_dimension(2, 5, Z5, 2)
    assert max(groups) == 4 and sum(len(v) for v in groups.values()) == 131
    for dim, cells in groups.items():
        assert all(dim <= min(f.dimension(), 4) for f in cells)
    assert all(not is_full_dimensional(f, Z5, 2) for f in enumerate_cells(2, 5) if f.dimension() < 4)


def test_k1_polytope_cells():
    Z = moment_curve_data(range(6), 3)
    assert cell_image_dimension((2, 3, 4, 5, 6, 7), Z, 2) == 2
    assert cell_image_dimension((2, 3, 7, 4, 5, 6), Z, 2) == 2
    assert cell_image_dimension((2, 7, 3, 4, 5, 6), Z, 2) == 1


def test_errors():
    with pytest.raises(DimensionError):
        cell_image_dimension((3, 4, 5, 6, 7), Z5, 4)
    with pytest.raises(DegeneracyError):
        cell_image_dimension((3, 4, 5, 6, 7), [[1, 0, 0, 0]] * 5, 2)
