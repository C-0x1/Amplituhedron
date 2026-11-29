import numpy as np

from amplituhedron.algebraic.plucker_ideal import ideal_contains_point
from amplituhedron.algebraic.positroid_variety import (
    dimension_agrees,
    positroid_equations,
    variety_dimension_at,
)
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.positroids.bridges import bridge_matrix
from amplituhedron.positroids.enumeration import enumerate_cells


def test_all_cells_of_gr24():
    cells = enumerate_cells(2, 4)
    assert len(cells) == 33 and all(dimension_agrees(f) for f in cells)
    assert variety_dimension_at((3, 4, 5, 6)) == 4 and variety_dimension_at((5, 6, 3, 4)) == 0


def test_seeded_cells_of_gr25():
    cells = enumerate_cells(2, 5)
    rng = np.random.default_rng(0)
    for index in rng.choice(len(cells), size=20, replace=False):
        assert dimension_agrees(cells[int(index)], seed=int(index))


def test_equations_vanish_on_the_cell_only():
    f = (2, 5, 4, 7)
    equations = positroid_equations(f)
    assert len(equations) == 1 + 2
    assert ideal_contains_point(equations, maximal_minors(bridge_matrix(f, [3, 5])))
    assert not ideal_contains_point(equations, maximal_minors(bridge_matrix((3, 4, 5, 6))))
    assert dimension_agrees((4, 5, 6, 7, 8, 9)) and dimension_agrees((2, 3, 4, 7, 6, 11))
