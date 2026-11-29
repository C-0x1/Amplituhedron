from fractions import Fraction
from itertools import product

from amplituhedron.tree.sign_variation import flip_positions, sign_pattern, var, var_bar


def test_reference_values():
    assert var([1, 0, -2, 3]) == 2 and var([0, 1, 1]) == 0 and var([]) == 0 and var([0, 0]) == 0
    assert var_bar([0, 1, 1]) == 1 and var_bar([1, 0, 0, 1]) == 2 and var_bar([]) == 0
    assert var_bar([0, 0, 0]) == 2 and var_bar([1, -1, 1]) == 2


def test_var_bar_is_the_maximum_over_sign_choices():
    for seq in product((-1, 0, 1), repeat=5):
        zeros = [i for i, x in enumerate(seq) if x == 0]
        best = 0
        for fill in product((-1, 1), repeat=len(zeros)):
            filled = list(seq)
            for i, s in zip(zeros, fill):
                filled[i] = s
            best = max(best, var(filled))
        assert var_bar(seq) == best >= var(seq)


def test_patterns():
    assert sign_pattern([2, 5, 0, -1]) == "++0-" and sign_pattern([Fraction(-1, 2)]) == "-"
    assert flip_positions([1, 0, -2, 3]) == [2, 3] and flip_positions([0, 0, 1]) == []
    assert len(flip_positions([3, -1, -1, 0, 2, -5])) == var([3, -1, -1, 0, 2, -5]) == 3
