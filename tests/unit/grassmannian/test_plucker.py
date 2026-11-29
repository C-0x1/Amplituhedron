from fractions import Fraction

import numpy as np

from amplituhedron.grassmannian.matrices import random_point, same_point
from amplituhedron.grassmannian.plucker import (
    extended,
    is_plucker_vector,
    matrix_from_plucker,
    normalize,
    plucker_coordinates,
    relation_violations,
    three_term_violations,
)

C = [[1, 0, -1, -2], [0, 1, 3, 4]]


def test_three_term_example():
    p = plucker_coordinates(C)
    assert p[(1, 2)] * p[(3, 4)] - p[(1, 3)] * p[(2, 4)] + p[(1, 4)] * p[(2, 3)] == 0
    assert three_term_violations(p, 4, 2) == [] and is_plucker_vector(p, 4, 2)
    assert extended(p, (2, 1)) == -p[(1, 2)] and extended(p, (1, 1)) == 0


def test_relations_on_random_points():
    rng = np.random.default_rng(3)
    for k, n in [(2, 5), (3, 6)]:
        for _ in range(5):
            p = plucker_coordinates(random_point(k, n, rng))
            assert not three_term_violations(p, n, k) and not relation_violations(p, n, k)


def test_violation_detected():
    p = dict(plucker_coordinates(C))
    p[(3, 4)] += 1
    assert three_term_violations(p, 4, 2) and relation_violations(p, 4, 2) and not is_plucker_vector(p, 4, 2)


def test_reconstruction_and_normalisation():
    rng = np.random.default_rng(9)
    for k, n in [(2, 4), (2, 5), (3, 6)]:
        M = random_point(k, n, rng)
        assert same_point(matrix_from_plucker(plucker_coordinates(M), n, k), M)
    q = normalize({(1, 2): Fraction(0), (1, 3): Fraction(4), (2, 3): Fraction(2)})
    assert q[(1, 3)] == 1 and q[(2, 3)] == Fraction(1, 2)
