from amplituhedron.core.subsets import (
    complement,
    cyclic_intervals,
    cyclic_shift_subset,
    gale_leq,
    k_subsets,
    merge_sign,
    rank_subset,
    shifted_sorted,
    unrank_subset,
)


def test_enumeration_and_ranking():
    assert k_subsets(4, 2) == [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    for r, I in enumerate(k_subsets(6, 3)):
        assert rank_subset(I, 6) == r and unrank_subset(r, 6, 3) == I


def test_cyclic_tools():
    assert complement((1, 3), 4) == (2, 4)
    assert cyclic_shift_subset((1, 4), 4) == (1, 2)
    assert cyclic_intervals(4, 2) == [(1, 2), (2, 3), (3, 4), (1, 4)]
    assert shifted_sorted((1, 2, 4), 3, 4) == (4, 1, 2)
    assert gale_leq((1, 2), (1, 3), 1, 4) and not gale_leq((1, 3), (1, 2), 1, 4)
    assert gale_leq((3, 4), (1, 2), 3, 4)


def test_merge_sign():
    assert merge_sign((1, 3), (2,)) == -1
    assert merge_sign((1, 2), (2, 3)) == 0
    assert merge_sign((1, 2), (3, 4)) == 1
