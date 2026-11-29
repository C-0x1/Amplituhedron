import math

import mpmath
import pytest

from amplituhedron.core.errors import DegeneracyError, DimensionError, ValidationError
from amplituhedron.numerical.error_propagation import (
    Tracked,
    interval_det,
    pipeline_error,
    propagate,
    to_intervals,
)


def test_interval_det_contains_five_and_has_positive_lower_bound():
    a = mpmath.iv.mpf([1.99, 2.01])
    d = mpmath.iv.mpf([2.99, 3.01])
    one = mpmath.iv.mpf(1)
    enclosure = interval_det([[a, one], [one, d]])
    assert enclosure.a <= 5 <= enclosure.b
    assert enclosure.a > 0


def test_to_intervals_encloses_each_entry():
    grid = to_intervals([[2, -3]], 0.01)
    assert grid[0][0].a <= 2 <= grid[0][0].b
    assert grid[0][1].a <= -3 <= grid[0][1].b
    assert grid[0][0].b - grid[0][0].a == pytest.approx(0.04, rel=1e-6)
    with pytest.raises(ValidationError):
        to_intervals([[1]], -0.1)


def test_interval_det_validates_shape_and_size():
    one = mpmath.iv.mpf(1)
    with pytest.raises(DimensionError):
        interval_det([[one, one]])
    with pytest.raises(ValidationError):
        interval_det([[one] * 7 for _ in range(7)])


def test_propagate_product_rule():
    value, sigma = propagate(lambda x, y: x * y, [2.0, 3.0], [0.1, 0.0])
    assert value == pytest.approx(6.0)
    assert sigma == pytest.approx(0.3)
    with pytest.raises(ValidationError):
        propagate(lambda x: x, [1.0], [0.1, 0.2])


def test_tracked_product_error_bound():
    assert (Tracked(1.0, 0.1) * Tracked(2.0, 0.1)).abs_err == pytest.approx(0.31)


def test_tracked_sums_quotients_and_reverse_operations():
    total = Tracked(1.0, 0.1) + Tracked(2.0, 0.2)
    assert total.value == pytest.approx(3.0) and total.abs_err == pytest.approx(0.3)
    difference = 5.0 - Tracked(2.0, 0.5)
    assert difference.value == pytest.approx(3.0) and difference.abs_err == pytest.approx(0.5)
    quotient = Tracked(1.0, 0.0) / Tracked(4.0, 0.0)
    assert quotient.value == pytest.approx(0.25) and quotient.abs_err == pytest.approx(0.0)
    inverse = 2.0 / Tracked(4.0, 0.0)
    assert inverse.value == pytest.approx(0.5)
    assert (-Tracked(1.5, 0.1)).value == pytest.approx(-1.5)
    assert (2.0 * Tracked(1.0, 0.1)).abs_err == pytest.approx(0.2)


def test_tracked_division_by_uncertain_zero_is_rejected():
    with pytest.raises(DegeneracyError):
        Tracked(1.0, 0.0) / Tracked(0.01, 0.1)
    with pytest.raises(ValidationError):
        Tracked(1.0, -0.1)


def test_relative_error_and_pipeline_dominance():
    assert Tracked(0.0, 0.1).relative_error() == math.inf
    report = pipeline_error([("alpha", Tracked(2.0, 0.2)), ("beta", Tracked(3.0, 0.03))])
    assert report["dominant_stage"] == "alpha"
    assert report["total"].value == pytest.approx(6.0)
    with pytest.raises(ValidationError):
        pipeline_error([])
