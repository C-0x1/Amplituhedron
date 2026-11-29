import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.exact_linalg import det
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.physics.loop_integrands import (
    four_point_one_loop,
    in_one_loop_amplituhedron,
    mhv_one_loop_integrand,
    two_loop_four_point_positivity,
)
from amplituhedron.physics.momentum_twistors import positive_twistors
from amplituhedron.tree.external_data import random_positive_data, twisted_shift
from amplituhedron.tree.mapping import amplituhedron_map


def lines(n, count, seed):
    Z = positive_twistors(n)
    return Z, [amplituhedron_map(s.matrix, Z) for s in sample_many(2, n, count, "wide", seed)]


def test_four_points():
    for Z in (positive_twistors(4), random_positive_data(4, 4, seed=5)):
        for sample in sample_many(2, 4, 4, "wide", seed=1):
            AB = amplituhedron_map(sample.matrix, Z)
            value = mhv_one_loop_integrand(AB, Z)
            assert value == four_point_one_loop(AB, Z) > 0 and in_one_loop_amplituhedron(AB, Z)
    with pytest.raises(ValidationError):
        four_point_one_loop([[1, 0, 0, 0], [0, 1, 0, 0]], positive_twistors(5))
    with pytest.raises(DegeneracyError):
        four_point_one_loop(positive_twistors(4)[:2], positive_twistors(4))


@pytest.mark.parametrize("n", [5, 6])
def test_cyclic_invariance_and_positivity(n):
    Z, points = lines(n, 4, seed=n)
    for AB in points:
        value = mhv_one_loop_integrand(AB, Z)
        assert value > 0 and mhv_one_loop_integrand(AB, twisted_shift(Z, 2)) == value
        assert in_one_loop_amplituhedron(AB, Z)
    assert not in_one_loop_amplituhedron([Z[0], Z[2]], Z)


def test_two_loop_positivity():
    Z = positive_twistors(4)
    top = [[1, 1, 0, -1], [0, 1, 2, 1]]
    bottom = [[1, 3, 3, 0], [0, 1, 4, 5]]
    AB, CD = amplituhedron_map(top, Z), amplituhedron_map(bottom, Z)
    assert in_one_loop_amplituhedron(AB, Z) and in_one_loop_amplituhedron(CD, Z)
    expected = det(top + bottom) > 0
    assert two_loop_four_point_positivity(AB, CD, Z) is expected
    assert two_loop_four_point_positivity(CD, AB, Z) is expected
    assert two_loop_four_point_positivity([AB[1], AB[0]], CD, Z) is expected
    other = [[1, 1, 1, 0], [0, 1, 2, 2]]
    EF = amplituhedron_map(other, Z)
    assert two_loop_four_point_positivity(AB, EF, Z) is (det(top + other) > 0)
    assert {expected, det(top + other) > 0} == {True, False}
    assert not two_loop_four_point_positivity(AB, AB, Z)
    assert not two_loop_four_point_positivity(AB, [Z[0], Z[2]], Z)
    with pytest.raises(ValidationError):
        two_loop_four_point_positivity(AB, AB, positive_twistors(5))
    with pytest.raises(ValidationError):
        mhv_one_loop_integrand([[1, 0, 0]], Z)
