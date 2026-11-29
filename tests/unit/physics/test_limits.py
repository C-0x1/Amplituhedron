from fractions import Fraction

import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.status import Status
from amplituhedron.physics.kinematics import Kinematics, random_kinematics
from amplituhedron.physics.limits import (
    collinear_limit_check,
    collinear_splitting,
    factorization_residue,
    pole_family,
    soft_factor,
    soft_limit_check,
)
from amplituhedron.physics.parke_taylor import mhv_amplitude


@pytest.mark.parametrize("n", [5, 6])
def test_mhv_soft_factor_is_exact(n):
    result = soft_limit_check(n, seed=n)
    assert (
        result.status is Status.NUMERIC and result.value["ratios"] == [1, 1, 1] and result.value["converges"]
    )
    kin = random_kinematics(n, seed=2)
    reduced = Kinematics(kin.lam[:-1], kin.lamt[:-1])
    assert mhv_amplitude(kin, 1, 2) == soft_factor(kin, n) * mhv_amplitude(reduced, 1, 2)


@pytest.mark.parametrize("soft", [6, 1, 4])
def test_nmhv_soft_limit_converges(soft):
    report = soft_limit_check(6, seed=2, s=soft, helicities=(-1, -1, -1, 1, 1, 1)).value
    errors = report["errors"]
    assert report["converges"] and errors[0] > errors[1] > errors[2] and errors[2] < Fraction(1, 20)


def test_soft_errors():
    with pytest.raises(ValidationError):
        soft_limit_check(4)
    with pytest.raises(ValidationError):
        soft_limit_check(5, s=1)
    collinear = Kinematics(((1, 0), (2, 0), (0, 1), (1, 1)), ((1, 2), (0, 1), (3, 1), (1, 1)))
    with pytest.raises(DegeneracyError):
        soft_factor(collinear, 2)


@pytest.mark.parametrize("minus,pair", [((1, 2), None), ((1, 5), (5, 6)), ((1, 6), (5, 6)), ((3, 4), (1, 2))])
def test_collinear_limit(minus, pair):
    result = collinear_limit_check(6, seed=1, minus=minus, pair=pair)
    errors = result.value["errors"]
    assert result.status is Status.NUMERIC and errors[0] > errors[1] > errors[2] and errors[2] < 1e-3


def test_splitting_coefficients():
    assert collinear_splitting(0.5, (1, 1, 1)) == pytest.approx(2.0)
    assert collinear_splitting(0.2, (-1, -1, 1)) == pytest.approx(0.04 / 0.4)
    assert collinear_splitting(0.2, (-1, 1, -1)) == pytest.approx(0.64 / 0.4)
    for bad in [(1, -1, -1), (1, 1, -1)]:
        with pytest.raises(ValidationError):
            collinear_splitting(0.3, bad)
    with pytest.raises(ValidationError):
        collinear_splitting(1.0, (1, 1, 1))
    with pytest.raises(ValidationError):
        collinear_limit_check(6, pair=(2, 4))


@pytest.mark.parametrize(
    "n,channel,hel,seed",
    [
        (6, (2, 3, 4), (-1, -1, -1, 1, 1, 1), 3),
        (6, (6, 1, 2), (-1, 1, -1, 1, -1, 1), 8),
        (7, (1, 2, 3), (-1, -1, 1, -1, 1, 1, 1), 5),
    ],
)
def test_factorisation_on_a_multi_particle_pole(n, channel, hel, seed):
    family = pole_family(n, channel, seed)
    assert abs(family(Fraction(1, 1000)).mandelstam(*channel)) < abs(
        family(Fraction(1, 10)).mandelstam(*channel)
    )
    result = factorization_residue(family, channel, hel)
    errors = result.value["errors"]
    assert result.status is Status.EXPERIMENTAL and result.value["expected_limit"] == -1
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.02


def test_factorisation_errors():
    with pytest.raises(ValidationError):
        pole_family(6, (1, 2), 0)
    with pytest.raises(ValidationError):
        pole_family(6, (1, 2, 4), 0)
