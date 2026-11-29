from amplituhedron.grassmannian.matrices import same_point
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.grassmannian.transformations import (
    column_permutation,
    cyclic_shift,
    cyclic_shift_power,
    gl_action,
    reflection,
    torus_action,
)
from amplituhedron.grassmannian.vandermonde import moment_matrix

POINTS = [moment_matrix(range(1, n + 1), k) for k, n in [(2, 5), (3, 6), (2, 4), (3, 5)]]
BOUNDARY = [[1, 1, 0, 0], [0, 0, 1, 1]]


def test_symmetries_preserve_positivity():
    for C in POINTS:
        assert classify(cyclic_shift(C)) is Positivity.TOTALLY_POSITIVE
        assert classify(reflection(C)) is Positivity.TOTALLY_POSITIVE
        assert classify(torus_action(range(1, len(C[0]) + 1), C)) is Positivity.TOTALLY_POSITIVE
        assert same_point(cyclic_shift_power(C, len(C[0])), C)
    assert classify(cyclic_shift(BOUNDARY)) is Positivity.TOTALLY_NONNEGATIVE
    assert classify(reflection(BOUNDARY)) is Positivity.TOTALLY_NONNEGATIVE


def test_basic_actions():
    C = POINTS[0]
    assert same_point(gl_action([[1, 2], [0, 1]], C), C)
    assert column_permutation([[1, 2, 3]], (3, 1, 2)) == [[3, 1, 2]]
    assert cyclic_shift([[1, 2, 3], [4, 5, 6]]) == [[2, 3, -1], [5, 6, -4]]
