import pytest
import sympy

from amplituhedron.cluster.rectangles import (
    rectangle_label,
    rectangles_quiver,
    rectangles_seed,
    rectangles_seed_symbolic,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.minors import minor
from amplituhedron.grassmannian.sampling import sample_positive


def test_labels_of_gr25():
    Q = rectangles_quiver(2, 5)
    assert sorted(Q.names) == [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (3, 4), (4, 5)]
    assert sorted(Q.mutable()) == [(1, 3), (1, 4)]
    assert rectangle_label(2, 3, 2) == (4, 5) and rectangle_label(0, 0, 3) == (1, 2, 3)
    assert len(rectangles_quiver(3, 6).mutable()) == 4 and rectangles_quiver(3, 6).size == 10
    with pytest.raises(ValidationError):
        rectangles_quiver(3, 3)


def test_first_mutation_of_gr24_is_the_plucker_relation():
    seed = rectangles_seed_symbolic(2, 4)
    p = {name: var for name, var in zip(seed.quiver.names, seed.variables)}
    assert seed.quiver.mutable() == [(1, 3)]
    new = seed.mutate((1, 3)).variables[seed.quiver.index((1, 3))]
    expected = (p[(1, 2)] * p[(3, 4)] + p[(1, 4)] * p[(2, 3)]) / p[(1, 3)]
    assert sympy.simplify(new - expected) == 0
    C = sample_positive(2, 4, seed=3).matrix
    numeric = rectangles_seed(C)
    assert numeric.mutate((1, 3)).variables[numeric.quiver.index((1, 3))] == minor(C, (2, 4))


def test_seed_values_are_plucker_coordinates():
    C = sample_positive(3, 6, seed=1).matrix
    seed = rectangles_seed(C)
    assert all(value == minor(C, name) > 0 for name, value in zip(seed.quiver.names, seed.variables))
