import mpmath
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.integrals.box import compare_box, four_mass_box, phi_closed, phi_integral

REFERENCE = "7.5422291378112679114"


def test_reference_value():
    with mpmath.workdps(30):
        reference = mpmath.mpf(REFERENCE)
        assert abs(phi_closed("0.1", "0.2", 30) - reference) < 1e-18
        assert abs(phi_integral("0.1", "0.2", 30) - reference) < 1e-18
        assert abs(phi_closed("0.1", "0.2", 30) - phi_integral("0.1", "0.2", 30)) < 1e-25
    assert four_mass_box("0.1", "0.2", 30) == phi_closed("0.1", "0.2", 30)


def test_symmetry_and_comparison():
    with mpmath.workdps(25):
        assert abs(phi_closed("0.1", "0.2", 25) - phi_closed("0.2", "0.1", 25)) < 1e-20
        assert abs(phi_closed(3, "0.5", 25) - phi_integral(3, "0.5", 25)) < 1e-18
    result = compare_box("0.05", "0.3", 25)
    assert (
        result.status is Status.NUMERIC
        and result.value["difference"] < 1e-18
        and result.value["digits"] == 25
    )
    assert result.provenance.references == ("UsyukinaDavydychev1993",)


def test_domain():
    with pytest.raises(ValidationError):
        phi_closed(-1, "0.2")
    with pytest.raises(ValidationError):
        phi_closed("0.4", "0.4")
    assert phi_integral("0.4", "0.4", 15) > 0
