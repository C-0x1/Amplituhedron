import mpmath
import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.numerical.sym2num import (
    compare_symbolic_numeric,
    first_failure,
    lambdify_mp,
    sample_points,
    verify_identity,
)

x, y = sympy.symbols("x y")


def test_trigonometric_identity_passes_numerically():
    report = verify_identity(sympy.sin(x) ** 2 + sympy.cos(x) ** 2, 1, [x])
    assert report.value["holds"] is True
    assert report.status is Status.NUMERIC


def test_polynomial_identity_passes_exactly():
    report = verify_identity((x + y) ** 2, x**2 + 2 * x * y + y**2, [x, y])
    assert report.value["holds"] is True
    assert report.status is Status.EXACT
    assert report.value["exact_points"] is True


def test_false_identity_reports_counterexample():
    report = verify_identity(x**2, x**3, [x])
    assert report.value["holds"] is False
    assert report.value["counterexample"] is not None
    assert report.status is Status.EXACT
    assert first_failure(x**2, x**3, [x]) == report.value["counterexample"]
    assert first_failure((x + 1) ** 2, x**2 + 2 * x + 1, [x]) is None


def test_symbolic_against_numerical_callable():
    agree = compare_symbolic_numeric(x**2, lambda t: t * t, [x], count=8, seed=2)
    assert agree.value["agree"] is True and agree.status is Status.NUMERIC
    disagree = compare_symbolic_numeric(x**2, lambda t: t * t + mpmath.mpf("1e-3"), [x], count=4)
    assert disagree.value["agree"] is False
    assert disagree.value["first_failure"] is not None


def test_sample_points_are_reproducible_and_in_domain():
    first = sample_points([x, y], 4, seed=5, domain="positive")
    assert first == sample_points([x, y], 4, seed=5, domain="positive")
    assert all(p[v] > 0 for p in first for v in (x, y))
    unit = sample_points([x], 6, seed=1, domain="unit")
    assert all(0 < p[x] <= 1 for p in unit)
    assert len(sample_points([x], 3, seed=0, domain="rational")) == 3
    with pytest.raises(ValidationError):
        sample_points([x], 1, domain="complex")


def test_lambdify_mp_evaluates_at_extra_precision():
    with mpmath.workdps(40):
        value = lambdify_mp(x**2 + 1, [x])(mpmath.mpf(3))
        assert value == 10
