from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.poset import (
    closure_poset,
    diamond_property,
    interval,
    is_eulerian,
    mobius,
    rank_generating_polynomial,
)


def test_poset_24():
    P = closure_poset(2, 4)
    assert P.number_of_nodes() == 33
    assert is_eulerian(P) and diamond_property(P)
    top = AffinePermutation.top_cell(2, 4)
    bottom = AffinePermutation((5, 6, 3, 4))
    assert top in interval(P, top, bottom) and bottom in interval(P, top, bottom)
    assert mobius(P, top, bottom) == 1 and mobius(P, bottom, top) == 0
    poly = rank_generating_polynomial(P)
    assert poly.subs(next(iter(poly.free_symbols)), 1) == 33


def test_poset_14():
    P = closure_poset(1, 4)
    assert P.number_of_nodes() == 15 and is_eulerian(P) and diamond_property(P)
