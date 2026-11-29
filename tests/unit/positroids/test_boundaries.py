from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.boundaries import (
    boundaries_by_matroids,
    boundary_cells,
    coboundary_cells,
    is_in_closure,
)
from amplituhedron.positroids.enumeration import enumerate_cells


def test_example():
    got = [g.values for g in boundary_cells((2, 5, 4, 7))]
    assert got == [(1, 6, 4, 7), (2, 5, 3, 8), (2, 5, 7, 4), (5, 2, 4, 7)]
    for k, n in [(2, 4), (2, 5), (3, 6)]:
        assert len(boundary_cells(AffinePermutation.top_cell(k, n))) == n


def test_methods_agree():
    for k, n in [(2, 4), (2, 5)]:
        cells = enumerate_cells(k, n)
        for f in cells:
            assert boundary_cells(f) == boundaries_by_matroids(f, cells)


def test_closure_and_coboundary():
    cells = enumerate_cells(2, 4)
    top = AffinePermutation.top_cell(2, 4)
    assert all(is_in_closure(g, top) for g in cells)
    assert not is_in_closure(top, (2, 5, 4, 7))
    assert coboundary_cells(boundary_cells(top)[0], cells) == [top]
