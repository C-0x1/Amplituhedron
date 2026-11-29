import sympy

from amplituhedron.grassmannian.minors import (
    count_minors,
    maximal_minors,
    minor,
    minor_vector,
    minors_symbolic,
    nonzero_minors,
)

C = [[1, 0, -1, -2], [0, 1, 3, 4]]


def test_exact_minors():
    m = maximal_minors(C)
    assert m == {(1, 2): 1, (1, 3): 3, (1, 4): 4, (2, 3): 1, (2, 4): 2, (3, 4): 2}
    assert list(m) == [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    assert minor(C, (2, 3)) == 1 and minor_vector(C) == [1, 3, 4, 1, 2, 2]
    assert nonzero_minors([[1, 1, 0, 0], [0, 0, 1, 1]]) == [(1, 3), (1, 4), (2, 3), (2, 4)]
    assert count_minors(6, 3) == 20


def test_symbolic():
    a, b, c, d, e, f = sympy.symbols("a b c d e f")
    m = minors_symbolic([[a, b, c], [d, e, f]])
    assert sympy.expand(m[(1, 3)] - (a * f - c * d)) == 0 and len(m) == 3
