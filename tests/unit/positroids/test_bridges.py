import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import random_positive_fraction
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.positroids.bridges import bridge_decomposition, bridge_matrix, bridge_matrix_symbolic
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.from_matrix import affine_from_matrix


def test_top_cell_example():
    dec = bridge_decomposition((3, 4, 5, 6))
    assert dec.bridges == ((1, 2), (2, 3), (1, 2), (2, 4)) and dec.base.values == (5, 6, 3, 4)
    m = maximal_minors(bridge_matrix((3, 4, 5, 6)))
    assert m == {(1, 2): 1, (1, 3): 1, (1, 4): 1, (2, 3): 1, (2, 4): 2, (3, 4): 1}
    assert len(bridge_matrix_symbolic((3, 4, 5, 6)).free_symbols) == 4
    with pytest.raises(ValidationError):
        bridge_matrix((3, 4, 5, 6), [1, 2])


@pytest.mark.parametrize("kn", [(2, 4), (2, 5), (3, 6)])
def test_every_cell(kn):
    rng = np.random.default_rng(1)
    for f in enumerate_cells(*kn):
        dec = bridge_decomposition(f)
        assert len(dec.bridges) == f.dimension()
        C = bridge_matrix(f, [random_positive_fraction(rng) for _ in dec.bridges])
        assert min(maximal_minors(C).values()) >= 0 and affine_from_matrix(C) == f
