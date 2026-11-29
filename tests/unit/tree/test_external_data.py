import pytest

from amplituhedron.core.errors import DimensionError, PositivityError, ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.status import Status
from amplituhedron.tree.external_data import (
    data_report,
    is_positive_data,
    moment_curve_data,
    ordered_minors,
    random_positive_data,
    standard_data,
    twisted_shift,
    validate_data,
)


def test_moment_curve_is_positive():
    Z = moment_curve_data([0, 1, 2, 3, 4], 3)
    assert is_positive_data(Z) and len(ordered_minors(Z)) == 10
    assert ordered_minors(Z)[(1, 2, 3)] == 2
    swapped = [Z[1], Z[0], *Z[2:]]
    assert not is_positive_data(swapped)
    assert not is_positive_data([[1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValidationError):
        moment_curve_data([0, 1], 0)


@pytest.mark.parametrize("n,d,k", [(6, 4, 2), (6, 5, 1)])
def test_twisted_shift_preserves_positivity_for_even_m(n, d, k):
    Z = moment_curve_data(range(n), d)
    shifted = twisted_shift(Z, k)
    assert is_positive_data(shifted) and shifted[-1] == [(-1) ** (k - 1) * x for x in Z[0]]


def test_twisted_shift_fails_for_odd_m():
    assert not is_positive_data(twisted_shift(moment_curve_data(range(5), 3), 2))


def test_validate_data():
    params = AmplituhedronParams(5, 2, 2)
    Z = standard_data(params)
    assert validate_data(Z, params) == Z and Z[1] == [1, 2, 4, 8]
    with pytest.raises(DimensionError):
        validate_data(moment_curve_data(range(5), 3), params)
    with pytest.raises(PositivityError):
        validate_data(Z[::-1][:1] + Z[1:4] + Z[:1], params)


@pytest.mark.parametrize("method", ["cauchy", "moment", "bridge"])
def test_random_positive_data(method):
    Z = random_positive_data(7, 5, seed=3, method=method)
    assert (len(Z), len(Z[0])) == (7, 5) and is_positive_data(Z)
    assert random_positive_data(7, 5, seed=3, method=method) == Z
    assert random_positive_data(7, 5, seed=4, method=method) != Z


def test_square_data_and_report():
    Z = random_positive_data(4, 4, seed=1)
    assert is_positive_data(Z) and random_positive_data(4, 4, seed=1) == Z
    with pytest.raises(ValidationError):
        random_positive_data(3, 4)
    report = data_report(moment_curve_data([0, 1, 2, 3], 3))
    assert report.status is Status.EXACT
    assert report.value["positive"] and report.value["rank"] == 3 and report.value["num_minors"] == 4
    assert report.value["min_minor"] == 2 and report.value["max_minor"] == 6
    assert not data_report([[1, 0], [0, -1]]).value["positive"]
