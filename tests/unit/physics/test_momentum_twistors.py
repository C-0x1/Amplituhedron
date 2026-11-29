import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.physics.kinematics import Kinematics, random_kinematics
from amplituhedron.physics.momentum_twistors import (
    four_bracket,
    kinematics_from_twistors,
    lamt_from_twistors,
    positive_twistors,
    random_twistors,
    square_from_brackets,
    twistors_from_kinematics,
)


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_twistors_define_conserving_kinematics(n):
    Z = random_twistors(n, seed=n)
    kin = kinematics_from_twistors(Z)
    assert kin.conserves_momentum() and [list(pair) for pair in kin.lamt] == lamt_from_twistors(Z)
    assert all(square_from_brackets(Z, i) == kin.square(i, i % n + 1) for i in range(1, n + 1))
    assert random_twistors(n, seed=n) == Z


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_round_trip(n):
    kin = random_kinematics(n, seed=3 * n)
    Z = twistors_from_kinematics(kin)
    again = kinematics_from_twistors(Z)
    assert again == kin and twistors_from_kinematics(again) == Z and Z[0][2:] == [0, 0]


def test_positive_twistors():
    Z = positive_twistors(7)
    assert all(four_bracket(Z, i, i + 1, j, j + 1) > 0 for i in range(1, 7) for j in range(i + 2, 7))
    assert four_bracket(Z, 1, 2, 3, 4) == -four_bracket(Z, 2, 1, 3, 4) == 12
    assert kinematics_from_twistors(Z).conserves_momentum()


def test_errors():
    kin = random_kinematics(5, 1)
    broken = Kinematics(kin.lam, kin.lamt[1:] + kin.lamt[:1])
    with pytest.raises(ValidationError):
        twistors_from_kinematics(broken)
    with pytest.raises(DegeneracyError):
        square_from_brackets([[1, 0, 1, 2], [2, 0, 0, 1], [1, 2, 3, 0], [1, 3, 1, 5]], 1)
