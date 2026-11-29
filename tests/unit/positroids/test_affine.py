import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation, as_affine


def test_examples():
    top = AffinePermutation((3, 4, 5, 6))
    assert (top.k, top.dimension(), top.length()) == (2, 4, 0)
    f = AffinePermutation((2, 5, 4, 7))
    assert (f.k, f.dimension(), f.one_line()) == (2, 2, (2, 1, 4, 3))
    g = AffinePermutation((4, 6, 3, 7, 5))
    assert g.loops() == [3, 5] and g.dimension() == 2 and g.k == 2
    z = AffinePermutation((3, 2))
    assert (z.k, z.dimension(), z.coloops(), z.loops()) == (1, 0, [1], [2])
    assert AffinePermutation.top_cell(3, 6).values == (4, 5, 6, 7, 8, 9)


def test_periodicity_inverse_and_constructors():
    f = AffinePermutation((2, 5, 4, 7))
    assert all(f(i + 4) == f(i) + 4 for i in range(-5, 6))
    g = f.inverse()
    assert all(g[(f(i) - 1) % 4] + ((f(i) - 1) // 4) * 4 == i for i in range(1, 5))
    assert AffinePermutation.from_one_line((2, 1, 4, 3)) == f
    assert AffinePermutation.from_one_line((1, 2), coloops=[1]).values == (3, 2)
    assert as_affine((3, 4, 5, 6)) == as_affine(AffinePermutation((3, 4, 5, 6)))
    assert "3" in f.to_latex() or "2" in f.to_latex()


@pytest.mark.parametrize("bad", [(1, 1, 5), (5, 6, 7), (0, 3), (), (2, 3, 5)])
def test_invalid(bad):
    with pytest.raises(ValidationError):
        AffinePermutation(bad)
