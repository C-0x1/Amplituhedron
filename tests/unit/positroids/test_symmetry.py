import pytest

from amplituhedron.grassmannian.duality import dual_point
from amplituhedron.grassmannian.transformations import cyclic_shift, reflection
from amplituhedron.positroids.bridges import bridge_matrix
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.from_matrix import affine_from_matrix
from amplituhedron.positroids.symmetry import dual_cell, reflect_cell, shift_cell


@pytest.mark.parametrize("kn", [(2, 4), (2, 5), (1, 4)])
def test_formulas_match_matrices(kn):
    for f in enumerate_cells(*kn):
        C = bridge_matrix(f)
        assert shift_cell(f) == affine_from_matrix(cyclic_shift(C))
        assert reflect_cell(f) == affine_from_matrix(reflection(C))
        assert dual_cell(f) == affine_from_matrix(dual_point(C))
        assert shift_cell(f, f.n) == f and reflect_cell(reflect_cell(f)) == f and dual_cell(dual_cell(f)) == f
