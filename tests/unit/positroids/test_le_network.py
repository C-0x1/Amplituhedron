import numpy as np

from amplituhedron.core.rng import random_positive_fraction
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.positroids.from_matrix import affine_from_matrix
from amplituhedron.positroids.le_diagram import LeDiagram, enumerate_le_diagrams
from amplituhedron.positroids.le_network import (
    affine_of_le,
    le_boxes,
    le_matrix,
    le_matrix_symbolic,
    le_of_affine,
)


def test_bijection_and_positivity():
    rng = np.random.default_rng(4)
    for (k, n), count in {(2, 4): 33, (2, 5): 131}.items():
        seen = set()
        for d in enumerate_le_diagrams(k, n):
            w = {box: random_positive_fraction(rng) for box in le_boxes(d)}
            M = le_matrix(d, w)
            assert min(maximal_minors(M).values()) >= 0
            f = affine_from_matrix(M)
            assert f == affine_of_le(d) and f.dimension() == d.dimension and le_of_affine(f) == d
            seen.add(f)
        assert len(seen) == count


def test_top_cell_and_symbolic():
    d = LeDiagram(((1, 1), (1, 1)), 4)
    assert affine_of_le(d).values == (3, 4, 5, 6)
    S = le_matrix_symbolic(d)
    assert S.shape == (2, 4) and len(S.free_symbols) == 4
