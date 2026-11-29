import pytest

from amplituhedron.core.errors import DimensionError
from amplituhedron.core.status import Status
from amplituhedron.numerical.certify import certified_sign, certify_positive, certify_with_intervals


def test_certify_positive_exact_input():
    report = certify_positive([[1, 1, 1], [0, 1, 2]])
    assert report.value is True
    assert report.status is Status.EXACT
    assert report.provenance.details["mode"] == "exact input"
    assert certify_positive([[1, 2], [2, 1]]).value is False


def test_certify_positive_float_copy_is_decided_on_stored_values():
    floats = [[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]
    report = certify_positive(floats)
    assert report.value is True
    assert report.status is Status.EXACT
    assert any("stored" in text for text in report.provenance.assumptions)


def test_certify_with_intervals_certified_and_undecided():
    assert certify_with_intervals([[1, 1, 1], [0, 1, 2]], 1e-12).value == "CERTIFIED"
    undecided = certify_with_intervals([[1, 1, 1], [0, 1, 2]], 0.5)
    assert undecided.value == "UNDECIDED"
    assert undecided.status is Status.NUMERIC


def test_certified_sign_branches():
    assert certified_sign((1.0, 2.0)) == "positive"
    assert certified_sign((-2.0, -1.0)) == "negative"
    assert certified_sign((0.0, 0.0)) == "zero"
    assert certified_sign((-1.0, 1.0)) == "undecided"


def test_shape_validation():
    with pytest.raises(DimensionError):
        certify_positive([[1], [2]])
    with pytest.raises(DimensionError):
        certify_with_intervals([[1], [2]], 0.1)
