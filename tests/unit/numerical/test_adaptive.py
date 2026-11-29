from fractions import Fraction

import mpmath
import pytest

from amplituhedron.core.errors import PrecisionError, ValidationError
from amplituhedron.core.exact_linalg import det as exact_det
from amplituhedron.core.status import Status
from amplituhedron.numerical.adaptive import adaptive_det, adaptive_evaluate, adaptive_sign, precision_needed
from amplituhedron.numerical.precision import digits_of_agreement


def hilbert(size):
    return [[Fraction(1, i + j + 1) for j in range(size)] for i in range(size)]


def test_adaptive_det_gives_fifteen_digits_and_lists_precisions():
    H = hilbert(8)
    result = adaptive_det(H, target_digits=15)
    assert digits_of_agreement(result.value, exact_det(H)) >= 15
    precisions = result.provenance.details["precisions"]
    assert precisions[0] == 20 and len(precisions) >= 2
    assert result.status is Status.NUMERIC


def test_adaptive_raises_when_no_agreement():
    with pytest.raises(PrecisionError):
        adaptive_evaluate(lambda digits: mpmath.mpf(digits))


def test_adaptive_validates_arguments():
    with pytest.raises(ValidationError):
        adaptive_evaluate(lambda digits: mpmath.mpf(1), start=1)


def test_adaptive_sign_reports_sign_or_undetermined():
    assert adaptive_sign(lambda digits: mpmath.mpf(-2) / 7).value == "negative"
    assert adaptive_sign(lambda digits: mpmath.mpf(3) / 7).value == "positive"
    assert adaptive_sign(lambda digits: mpmath.mpf(0)).value == "undetermined"
    assert adaptive_sign(lambda digits: mpmath.mpf(digits)).value == "undetermined"


def test_precision_needed_returns_the_agreeing_precision():
    needed = precision_needed(lambda digits: mpmath.sqrt(2))
    assert isinstance(needed, int) and needed >= 40
