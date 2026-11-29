from fractions import Fraction

from amplituhedron.core.rng import make_rng, random_fraction_matrix, random_positive_fraction, spawn_seeds


def test_seeds():
    seeds = spawn_seeds(1, 3)
    assert seeds == spawn_seeds(1, 3) and len(set(seeds)) == 3 and all(isinstance(s, int) for s in seeds)


def test_reproducible_matrices():
    a = random_fraction_matrix(make_rng(5), 2, 3)
    assert a == random_fraction_matrix(make_rng(5), 2, 3)
    assert all(isinstance(x, Fraction) and -9 <= x <= 9 for row in a for x in row)
    assert make_rng().integers(0, 10**6) == make_rng().integers(0, 10**6)
    x = random_positive_fraction(make_rng(1))
    assert x > 0
