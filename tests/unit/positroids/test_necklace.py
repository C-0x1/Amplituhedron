from amplituhedron.positroids.matroid import bases_from_matrix
from amplituhedron.positroids.necklace import (
    affine_from_necklace,
    is_necklace,
    necklace_from_affine,
    necklace_from_bases,
)

EXPECTED = {
    (3, 4, 5, 6): ((1, 2), (2, 3), (3, 4), (1, 4)),
    (2, 5, 4, 7): ((1, 3), (2, 3), (1, 3), (1, 4)),
    (4, 6, 3, 7, 5): ((1, 2), (2, 4), (1, 4), (1, 4), (1, 2)),
}


def test_necklaces():
    for values, neck in EXPECTED.items():
        assert necklace_from_affine(values) == neck
        assert affine_from_necklace(neck).values == values and is_necklace(neck)


def test_from_bases_and_axioms():
    assert necklace_from_bases(bases_from_matrix([[1, 1, 0, 0], [0, 0, 1, 1]]), 4) == EXPECTED[(2, 5, 4, 7)]
    assert not is_necklace(((1, 2), (3, 4), (3, 4), (1, 4))) and not is_necklace(((1,), (1, 2)))
