import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.decorated import DecoratedPermutation

CELLS = [(3, 4, 5, 6), (2, 5, 4, 7), (5, 6, 3, 4), (3, 6, 5, 4), (4, 6, 3, 7, 5)]


def test_round_trip_and_rank():
    for values in CELLS:
        d = DecoratedPermutation.from_affine(values)
        assert d.to_affine().values == values and d.k == d.to_affine().k == len(d.anti_excedances())


def test_statistics():
    assert DecoratedPermutation.from_affine((3, 4, 5, 6)).anti_excedances() == {1, 2}
    assert DecoratedPermutation.from_affine((2, 5, 4, 7)).anti_excedances() == {1, 3}
    assert DecoratedPermutation.from_affine((4, 6, 3, 7, 5)).anti_excedances() == {1, 2}
    top = DecoratedPermutation.from_affine((3, 4, 5, 6))
    assert top.crossings() > 0 and top.cycle_type() == (2, 2) and len(top.weak_excedances()) == 2
    zero = DecoratedPermutation.from_affine((5, 6, 3, 4))
    assert zero.coloops == {1, 2} and zero.chords() == [] and "underline" in zero.to_latex()
    assert DecoratedPermutation.from_affine((2, 5, 4, 7)).crossings() == 0


def test_validation():
    with pytest.raises(ValidationError):
        DecoratedPermutation((2, 1), frozenset({1}))
    with pytest.raises(ValidationError):
        DecoratedPermutation((1, 1))
