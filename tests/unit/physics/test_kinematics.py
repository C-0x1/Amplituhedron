import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.status import Status
from amplituhedron.physics.kinematics import (
    Kinematics,
    four_point_example,
    hodges_lambda_tilde,
    random_kinematics,
    validate_kinematics,
)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_random_kinematics_conserve_momentum(n):
    kin = random_kinematics(n, seed=n)
    assert kin.n == n and kin.conserves_momentum() and kin.is_on_shell()
    assert kin == random_kinematics(n, seed=n) and kin != random_kinematics(n, seed=n + 1)
    report = validate_kinematics(kin)
    assert report.status is Status.EXACT and report.value["valid"] and report.value["violations"] == []
    assert all(kin.mandelstam(i, j) == kin.angle(i, j) * kin.square(i, j) for i in (1, 2) for j in (3, 4))


def test_four_points():
    kin = four_point_example()
    s, t, u = kin.mandelstam(1, 2), kin.mandelstam(2, 3), kin.mandelstam(1, 3)
    assert s == kin.mandelstam(3, 4) and t == kin.mandelstam(4, 1) and s + t + u == 0 and s != 0
    assert kin.mandelstam(1, 2, 3) == 0 and kin.total_momentum() == [[0, 0], [0, 0]]


def test_gram_determinant():
    kin = random_kinematics(6, 2)
    assert kin.gram_determinant(range(1, 6)) == 0 and kin.gram_determinant((1, 2, 3, 4)) != 0
    assert random_kinematics(7, 2).gram_determinant((2, 3, 4, 6, 7)) == 0


def test_violations_are_listed():
    kin = random_kinematics(6, 4)
    lamt = [list(pair) for pair in kin.lamt]
    lamt[0][0] += 1
    broken = Kinematics(kin.lam, tuple(tuple(pair) for pair in lamt))
    report = validate_kinematics(broken).value
    assert not report["valid"] and "momentum is not conserved" in report["violations"]
    assert broken.gram_determinant(range(1, 6)) == 0
    collinear = Kinematics(((1, 0), (2, 0), (0, 1), (1, 1)), ((1, 2), (0, 1), (3, 1), (1, 1)))
    listed = validate_kinematics(collinear).value["violations"]
    assert "<1 2> vanishes" in listed and any("planar invariant" in text for text in listed)
    square_zero = Kinematics(((1, 0), (1, 1), (0, 1), (2, 1)), ((1, 2), (2, 4), (3, 1), (1, 1)))
    assert "[1 2] vanishes" in validate_kinematics(square_zero).value["violations"]


def test_errors():
    with pytest.raises(ValidationError):
        Kinematics(((1, 0), (0, 1)), ((1, 0), (0, 1)))
    with pytest.raises(ValidationError):
        random_kinematics(3)
    with pytest.raises(ValidationError):
        hodges_lambda_tilde([[1, 0, 0], [0, 1, 0], [1, 1, 1]])
    with pytest.raises(DegeneracyError):
        hodges_lambda_tilde([[1, 0, 1, 2], [2, 0, 0, 1], [1, 2, 3, 0], [1, 3, 1, 5]])
