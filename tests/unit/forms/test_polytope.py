from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.core.status import Status
from amplituhedron.forms.polytope import (
    canonical_form,
    canonical_function,
    canonical_function_symbolic,
    independence_check,
    spurious_poles,
)
from amplituhedron.forms.simplex import chart_symbols, simplex_function
from amplituhedron.forms.triangulations import bcfw_m4, fan
from amplituhedron.grassmannian.sampling import sample_many
from amplituhedron.tree.external_data import moment_curve_data

PENTAGON = moment_curve_data(range(5), 3)
SIX = moment_curve_data(range(6), 5)
Y6 = [6, 15, 55, 225, 979]


def test_pentagon_is_independent_of_the_fan():
    Y = (15, 40, 130)
    assert all(canonical_function(Y, PENTAGON, fan(5, 2, ref)) == Fraction(13, 18000) for ref in range(1, 6))
    report = independence_check(Y, PENTAGON)
    assert report.status is Status.EXACT and report.value["independent"] and report.value["spurious"] == []
    assert report.value["value"] == Fraction(13, 18000) == canonical_function(Y, PENTAGON)


def test_six_points_in_four_dimensions():
    assert canonical_function(Y6, SIX) == Fraction(13, 114048) == canonical_function(Y6, SIX, bcfw_m4(6))
    assert simplex_function(Y6, SIX, (1, 2, 3, 4, 5)) == Fraction(1, 1368576)
    labels = (1, 2, 3, 4, 5, 6)
    identity = sum((-1) ** t * simplex_function(Y6, SIX, labels[: 5 - t] + labels[6 - t :]) for t in range(6))
    assert identity == 0
    assert independence_check(Y6, SIX).value["independent"]


def test_spurious_poles_at_the_centroid():
    centroid = (5, 10, 30)
    for ref in (1, 2, 4, 5):
        with pytest.raises(DegeneracyError):
            canonical_function(centroid, PENTAGON, fan(5, 2, ref))
    assert canonical_function(centroid, PENTAGON, fan(5, 2, 3)) == Fraction(7, 500)
    assert canonical_function(centroid, PENTAGON) == Fraction(7, 500)
    report = independence_check(centroid, PENTAGON).value
    assert (
        report["spurious"] == [1, 2, 4, 5] and report["value"] == Fraction(7, 500) and report["independent"]
    )
    assert spurious_poles(PENTAGON, 1) == [(1, 3), (1, 4)] and spurious_poles(PENTAGON, 3) == [(1, 3), (3, 5)]
    assert spurious_poles(moment_curve_data(range(3), 3)) == []
    with pytest.raises(DegeneracyError):
        canonical_function(PENTAGON[0], PENTAGON)


def test_positive_inside_a_heptagon():
    Z = moment_curve_data(range(7), 3)
    for sample in sample_many(1, 7, 50, "wide", seed=3):
        Y = [sum(c * row[j] for c, row in zip(sample.matrix[0], Z)) for j in range(3)]
        assert canonical_function(Y, Z) > 0


def test_symbolic_function_and_form():
    y1, y2 = chart_symbols(2)
    expr = canonical_function_symbolic(PENTAGON)
    point = {y1: sympy.Rational(8, 3), y2: sympy.Rational(26, 3)}
    assert expr.subs(point) == sympy.Rational(13, 18000) * 15**3
    assert sympy.simplify(expr - canonical_function_symbolic(PENTAGON, ref=4)) == 0
    form = canonical_form(PENTAGON)
    assert form.is_top_form and form.top_coefficient() == expr
    assert sympy.degree(sympy.fraction(expr)[1], y1) + 0 >= 2
