import mpmath
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.integrals.iterated import goncharov_G, hpl


def test_weight_one_and_two():
    with mpmath.workdps(20):
        assert abs(goncharov_G((2,), "0.4", 20) - mpmath.log("0.8")) < 1e-15
        assert abs(goncharov_G((-1,), "0.4", 20) - mpmath.log("1.4")) < 1e-15
        assert abs(goncharov_G((0, 1), "0.4", 20) + mpmath.polylog(2, mpmath.mpf("0.4"))) < 1e-15
        assert abs(goncharov_G((0, 0), "0.4", 20) - mpmath.log("0.4") ** 2 / 2) < 1e-15
    assert goncharov_G((), 3, 20) == 1


def test_weight_three():
    assert abs(goncharov_G((0, 0, 1), "0.4", 12) + mpmath.polylog(3, mpmath.mpf("0.4"))) < 1e-9


def test_shuffle_relation():
    a, b, x = 2, -1, "0.5"
    product = goncharov_G((a,), x, 15) * goncharov_G((b,), x, 15)
    assert abs(product - goncharov_G((a, b), x, 15) - goncharov_G((b, a), x, 15)) < 1e-10


def test_harmonic_polylogarithms():
    x = mpmath.mpf("0.4")
    assert abs(hpl((1,), "0.4", 15) + mpmath.log(1 - x)) < 1e-12
    assert abs(hpl((0, 1), "0.4", 15) - mpmath.polylog(2, x)) < 1e-12
    assert abs(hpl((-1,), "0.4", 15) - mpmath.log(1 + x)) < 1e-12
    assert abs(hpl((0, -1), "0.4", 15) + mpmath.polylog(2, -x)) < 1e-12
    assert abs(hpl((0,), "0.4", 15) - mpmath.log(x)) < 1e-12


def test_unsupported_arguments():
    with pytest.raises(ValidationError):
        goncharov_G((1, 0), "0.4")
    with pytest.raises(ValidationError):
        goncharov_G(("0.2",), "0.4")
    with pytest.raises(ValidationError):
        goncharov_G((2,), -1)
    with pytest.raises(ValidationError):
        hpl((2,), "0.4")
