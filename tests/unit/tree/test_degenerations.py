from fractions import Fraction

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.tree.degenerations import (
    collinear_limit,
    degeneration_report,
    soft_limit,
    track_brackets,
    vanishing_orders,
)
from amplituhedron.tree.external_data import is_positive_data, moment_curve_data

Z = moment_curve_data(range(1, 7), 4)
C = sample_positive(2, 6, seed=4).matrix
TS = [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]


def test_limits_stay_positive():
    assert collinear_limit(Z, 3, 1) == Z and collinear_limit(Z, 3, 0)[3] == Z[2]
    assert all(is_positive_data(collinear_limit(Z, 3, t)) for t in TS)
    assert all(is_positive_data(soft_limit(Z, 3, t)) for t in TS)
    assert soft_limit(Z, 3, 1, a=0, b=0) == Z and not is_positive_data(soft_limit(Z, 3, 0))
    for bad in (0, 6):
        with pytest.raises(ValidationError):
            collinear_limit(Z, bad, 1)
    for bad in (1, 6):
        with pytest.raises(ValidationError):
            soft_limit(Z, bad, 1)
    with pytest.raises(ValidationError):
        soft_limit(Z, 3, 1, a=-1)


def test_collinear_limit_kills_one_bracket_linearly():
    def family(t):
        return collinear_limit(Z, 3, t)

    table = track_brackets(family, TS, C, 2)
    assert table[(3, 4)][1] == table[(3, 4)][0] / 10 and table[(3, 4)][2] == table[(3, 4)][0] / 100
    orders = vanishing_orders(family, TS, C, 2)
    assert orders[(3, 4)] == 1 and all(v == 0 for labels, v in orders.items() if labels != (3, 4))
    report = degeneration_report(family, TS, C, 2)
    assert report.status is Status.NUMERIC and report.value["vanishing"] == [(3, 4)]
    assert report.value["positive_along_family"] and len(report.value["brackets"][(1, 2)]) == 3
    with pytest.raises(ValidationError):
        vanishing_orders(family, [Fraction(1, 2)], C, 2)


def test_soft_limit_for_m4():
    Z7 = moment_curve_data(range(1, 8), 5)
    C1 = sample_positive(1, 7, seed=6).matrix

    def family(t):
        return soft_limit(Z7, 4, t)

    orders = vanishing_orders(family, TS, C1, 4)
    assert {labels for labels, v in orders.items() if v == 1} == {(2, 3, 4, 5), (3, 4, 5, 6)}
    assert all(v in (0, 1) for v in orders.values())


def test_identically_vanishing_brackets_are_marked():
    def family(t):
        return [[1, 0], [1, 0], [1, t]]

    orders = vanishing_orders(family, TS, [[1, 1, 1]], 1)
    assert orders == {(1,): 1, (2,): 1, (3,): 1}
    flat = vanishing_orders(lambda t: [[1, 0], [2, 0], [1, 1]], TS, [[1, 1, 0]], 1)
    assert flat[(1,)] is None and flat[(2,)] is None and flat[(3,)] == 0
