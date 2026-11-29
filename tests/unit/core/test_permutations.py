from amplituhedron.core.permutations import (
    compose,
    cycles,
    inverse_perm,
    inversions,
    is_permutation,
    perm_sign,
)


def test_permutations():
    assert perm_sign((2, 1, 3)) == -1 and perm_sign((1, 2, 3)) == 1 and inversions((3, 2, 1)) == 3
    assert compose((2, 3, 1), (2, 3, 1)) == (3, 1, 2)
    assert compose((2, 3, 1), inverse_perm((2, 3, 1))) == (1, 2, 3)
    assert cycles((2, 1, 3)) == [(1, 2), (3,)]
    assert is_permutation((3, 1, 2)) and not is_permutation((1, 1, 2))
