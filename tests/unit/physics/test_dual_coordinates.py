import pytest

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.physics.dual_coordinates import (
    cross_ratio,
    hexagon_cross_ratios,
    is_dual_conformal_invariant,
    planar_invariant,
    x_squared,
)
from amplituhedron.physics.momentum_twistors import (
    kinematics_from_twistors,
    positive_twistors,
    random_twistors,
)


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_distances_are_planar_invariants(n):
    Z = random_twistors(n, seed=10 + n)
    kin = kinematics_from_twistors(Z)
    for i in range(1, n + 1):
        assert x_squared(Z, i, i + 1) == 0 == planar_invariant(kin, i, i + 1)
        for j in range(i + 2, i + n - 1):
            assert x_squared(Z, i, j) == planar_invariant(kin, i, j) == x_squared(Z, j, i)
    assert planar_invariant(kin, 1, 3) == kin.mandelstam(1, 2)


def test_hexagon_cross_ratios_are_dual_conformal():
    Z = random_twistors(6, seed=2)
    u, v, w = hexagon_cross_ratios(Z)
    assert (
        u == cross_ratio(Z, 1, 3, 4, 6)
        and v == cross_ratio(Z, 2, 4, 5, 7)
        and w == cross_ratio(Z, 3, 5, 6, 8)
    )
    assert all(is_dual_conformal_invariant(hexagon_cross_ratios, Z, seed) for seed in range(3))
    assert not is_dual_conformal_invariant(lambda rows: x_squared(rows, 1, 3), Z, 0)
    assert hexagon_cross_ratios(positive_twistors(6))[0] > 0


def test_degenerate_input():
    Z = [[1, 0, 1, 2], [2, 0, 0, 1], [1, 2, 3, 0], [1, 3, 1, 5], [0, 1, 2, 2]]
    with pytest.raises(DegeneracyError):
        x_squared(Z, 2, 4)
    with pytest.raises(DegeneracyError):
        cross_ratio(positive_twistors(6), 1, 3, 2, 5)
