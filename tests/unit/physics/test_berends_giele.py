from fractions import Fraction

import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.physics.berends_giele import (
    gauge_check,
    gluon_amplitude,
    nmhv_split_six,
    polarization,
    standard_amplitude,
)
from amplituhedron.physics.kinematics import random_kinematics
from amplituhedron.physics.parke_taylor import anti_mhv_amplitude, mhv_amplitude
from amplituhedron.physics.spinors import dot

OTHER = ((Fraction(11), Fraction(3)), (Fraction(7), Fraction(13)))


@pytest.mark.parametrize("n", [4, 5])
def test_all_plus_and_single_minus_vanish(n):
    kin = random_kinematics(n, seed=n)
    assert gluon_amplitude(kin, [1] * n) == 0 and gluon_amplitude(kin, [-1] * n) == 0
    for position in range(n):
        hel = [1] * n
        hel[position] = -1
        assert gluon_amplitude(kin, hel) == 0


@pytest.mark.parametrize(
    "n,minus", [(4, (1, 2)), (4, (1, 3)), (5, (1, 2)), (5, (1, 4)), (6, (1, 2)), (6, (2, 5))]
)
def test_mhv_amplitudes_match_parke_taylor(n, minus):
    kin = random_kinematics(n, seed=10 + n)
    hel = [-1 if i in minus else 1 for i in range(1, n + 1)]
    assert standard_amplitude(kin, hel) == mhv_amplitude(kin, *minus) == 2 * gluon_amplitude(kin, hel)
    assert gauge_check(kin, hel, OTHER)


def test_anti_mhv_and_gauge_invariance():
    kin = random_kinematics(5, seed=4)
    assert standard_amplitude(kin, (-1, -1, -1, 1, 1)) == anti_mhv_amplitude(kin, 4, 5)
    six = random_kinematics(6, seed=4)
    assert standard_amplitude(six, (-1, 1, -1, 1, -1, -1)) == anti_mhv_amplitude(six, 2, 4)
    assert gauge_check(kin, (-1, 1, -1, -1, 1), OTHER)


@pytest.mark.parametrize("seed", [1, 2])
def test_split_helicity_six_point_amplitude(seed):
    kin = random_kinematics(6, seed=seed)
    assert standard_amplitude(kin, (-1, -1, -1, 1, 1, 1)) == nmhv_split_six(kin)
    assert gauge_check(kin, (-1, -1, -1, 1, 1, 1), OTHER)


def test_polarizations_are_transverse_and_normalised():
    kin = random_kinematics(5, seed=6)
    plus, minus = polarization(kin, 2, 1), polarization(kin, 2, -1)
    p = kin.momentum(2)
    assert dot(plus, p) == 0 and dot(minus, p) == 0 and dot(plus, plus) == 0 and dot(plus, minus) != 0
    with pytest.raises(DegeneracyError):
        polarization(kin, 2, 1, (kin.lam[1], (Fraction(1), Fraction(1))))
    with pytest.raises(DegeneracyError):
        polarization(kin, 2, -1, ((Fraction(1), Fraction(1)), kin.lamt[1]))


def test_errors():
    kin = random_kinematics(5, seed=6)
    with pytest.raises(ValidationError):
        gluon_amplitude(kin, (1, 1, 1))
    with pytest.raises(ValidationError):
        gluon_amplitude(kin, (1, 1, 0, 1, 1))
    with pytest.raises(ValidationError):
        nmhv_split_six(kin)
