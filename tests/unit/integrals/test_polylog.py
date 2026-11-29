import mpmath
import pytest

from amplituhedron.core.configuration import override
from amplituhedron.core.errors import ValidationError
from amplituhedron.integrals.polylog import (
    bloch_wigner,
    five_term_residual,
    inversion_residual,
    li,
    reflection_residual,
    rogers_L,
    working_digits,
)


def test_functional_equations_at_thirty_digits():
    assert abs(five_term_residual("0.3", "0.45", 30)) < 1e-25
    assert abs(inversion_residual("-2.5", 30)) < 1e-25
    assert abs(reflection_residual("0.3", 30)) < 1e-25
    assert abs(five_term_residual("0.9", "0.05", 30)) < 1e-25


def test_special_values():
    with mpmath.workdps(30):
        assert abs(li(2, 1, 30) - mpmath.pi**2 / 6) < 1e-25
        assert abs(li(2, "0.5", 30) - (mpmath.pi**2 / 12 - mpmath.log(2) ** 2 / 2)) < 1e-25
        assert abs(li(1, "0.25", 30) + mpmath.log("0.75")) < 1e-25
        assert abs(rogers_L("0.5", 30) - mpmath.pi**2 / 12) < 1e-25


def test_precision_follows_the_configuration():
    assert working_digits(17) == 17
    with override(precision_digits=22):
        assert working_digits() == 22 and abs(reflection_residual("0.3")) < 1e-18


def test_bloch_wigner():
    with mpmath.workdps(25):
        z = mpmath.mpc("0.3", "0.7")
        assert abs(bloch_wigner(z, 25) + bloch_wigner(mpmath.conj(z), 25)) < 1e-20
        assert abs(bloch_wigner(z, 25) + bloch_wigner(1 / z, 25)) < 1e-20
        assert abs(bloch_wigner(z, 25) + bloch_wigner(1 - z, 25)) < 1e-20
        assert bloch_wigner("0.4", 25) == 0 and bloch_wigner(1, 25) == 0 and bloch_wigner(0, 25) == 0
        top = mpmath.exp(mpmath.mpc(0, mpmath.pi / 3))
        assert abs(bloch_wigner(top, 25) - mpmath.mpf("1.0149416064096536250")) < 1e-18


def test_domains():
    for call in (lambda: rogers_L(2), lambda: inversion_residual(1), lambda: reflection_residual(-1)):
        with pytest.raises(ValidationError):
            call()
