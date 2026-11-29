import mpmath
import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.integrals.ibp import (
    T,
    bubble,
    bubble_ibp_residual,
    ibp_report,
    reduce_tadpole,
    tadpole,
    tadpole_ibp_residual,
)


def test_identities_hold_for_non_integer_parameters():
    assert abs(bubble_ibp_residual("1.3", "0.7", "3.6", "2.5", 30)) < 1e-20
    assert abs(bubble_ibp_residual("0.4", "1.9", "5.2", "0.3", 30)) < 1e-20
    assert abs(tadpole_ibp_residual("1.3", "3.7", "2.2", 30)) < 1e-20
    report = ibp_report(30)
    assert report.status is Status.NUMERIC
    assert all(r < 1e-20 for values in report.value["residuals"].values() for r in values)


def test_a_wrong_identity_is_detected():
    wrong = 2 * bubble("1.3", "0.7", "3.6", "2.5", 20) - bubble("0.3", "1.7", "3.6", "2.5", 20)
    assert abs(wrong) > 1e-3 and abs(tadpole("1.3", "3.7", "2.2", 20)) > 1e-3


def test_known_values():
    with mpmath.workdps(25):
        assert abs(tadpole(1, "3", "4", 25) - mpmath.gamma("-0.5") * 2) < 1e-20
        assert abs(bubble(1, 1, 3, 4, 25) - mpmath.pi ** mpmath.mpf("1.5") / 2) < 1e-20


def test_reduction_to_the_master_integral():
    d, m2 = sympy.symbols("d m2")
    assert sympy.simplify(reduce_tadpole(2, d, m2) - (2 - d) / (2 * m2) * T(1)) == 0
    assert reduce_tadpole(1, d, m2) == T(1) and reduce_tadpole(2) == reduce_tadpole(2, d, m2)
    coefficient = (reduce_tadpole(3, d, m2) / T(1)).subs(
        {d: sympy.Rational(37, 10), m2: sympy.Rational(11, 5)}
    )
    with mpmath.workdps(25):
        ratio = tadpole(3, "3.7", "2.2", 25) / tadpole(1, "3.7", "2.2", 25)
        assert abs(ratio - mpmath.mpf(coefficient.p) / coefficient.q) < 1e-20
    with pytest.raises(ValidationError):
        reduce_tadpole(0)
