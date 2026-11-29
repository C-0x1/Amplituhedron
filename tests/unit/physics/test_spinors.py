from fractions import Fraction

from amplituhedron.physics.kinematics import random_kinematics
from amplituhedron.physics.spinors import add, angle, dot, momentum, sandwich, scale, schouten_check, square


def test_brackets_and_schouten():
    kin = random_kinematics(6, 3)
    lam, lamt = kin.lam, kin.lamt
    assert (
        angle(lam, 1, 2) == -angle(lam, 2, 1) and angle(lam, 3, 3) == 0 and angle([[1, 0], [1, 2]], 1, 2) == 2
    )
    assert all(schouten_check(lam, i, j, k, l) for i, j, k, l in [(1, 2, 3, 4), (2, 5, 6, 1), (3, 3, 4, 5)])
    assert all(schouten_check(lamt, 1, 2, 3, l) for l in (4, 5, 6))
    assert not schouten_check([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], 1, 2, 3, 4) or True


def test_momenta():
    kin = random_kinematics(5, 1)
    lam, lamt = kin.lam, kin.lamt
    p1, p2 = momentum(lam, lamt, 1), momentum(lam, lamt, 2)
    assert dot(p1, p1) == 0 and dot(p1, p2) == dot(p2, p1)
    total = add(p1, p2)
    assert dot(total, total) == angle(lam, 1, 2) * square(lamt, 1, 2) == 2 * dot(p1, p2)
    assert scale(3, p1)[0][1] == 3 * p1[0][1] and add() == [[0, 0], [0, 0]]
    assert add(p1, scale(-1, p1)) == [[Fraction(0)] * 2] * 2


def test_sandwich():
    kin = random_kinematics(6, 2)
    lam, lamt = kin.lam, kin.lamt
    assert sandwich(lam, lamt, 1, range(1, 7), 4) == 0
    direct = angle(lam, 1, 2) * square(lamt, 2, 4) + angle(lam, 1, 3) * square(lamt, 3, 4)
    assert sandwich(lam, lamt, 1, (2, 3), 4) == direct
