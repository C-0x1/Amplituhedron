from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.forms.symbolic import (
    denominator_factors,
    expressions_equal,
    lambdify_exact,
    numerator_degree,
    together_factored,
)

x, y = sympy.symbols("x y")


def test_expressions_equal():
    proved = expressions_equal((x + 1) ** 2, x**2 + 2 * x + 1)
    assert proved.value is True and proved.status is Status.EXACT
    different = expressions_equal(x, x + 1)
    assert different.value is False and different.status is Status.EXACT
    rational = expressions_equal(1 / x + 1 / y, (x + y) / (x * y), (x, y))
    assert rational.value and rational.status is Status.EXACT
    assert not expressions_equal(1 / (x * y), 1 / (x * (y + x - x * y)), trials=3).value


def test_evidence_when_simplification_does_not_decide(monkeypatch):
    monkeypatch.setattr(sympy, "simplify", lambda e, **kwargs: e)
    evidence = expressions_equal(sympy.sin(x) ** 2, 1 - sympy.cos(x) ** 2, trials=3)
    assert evidence.value is True and evidence.status is Status.NUMERIC
    assert "3 random point(s)" in evidence.provenance.assumptions[0]
    transcendental = expressions_equal(sympy.sin(x), sympy.cos(x))
    assert transcendental.value is False and transcendental.status is Status.NUMERIC
    with_poles = expressions_equal(1 / (x - 1) + x, x + 1 / (x - 1) + 0 * y, (x, y), trials=2)
    assert with_poles.value is True


def test_factored_forms():
    expr = 1 / x + 1 / (x * y**2)
    assert denominator_factors(expr) == [(x, 1), (y, 2)] and denominator_factors(x + y) == []
    assert together_factored(expr) == (y**2 + 1) / (x * y**2)
    assert numerator_degree(expr, (x, y)) == 2 and numerator_degree((x**3 * y + 1) / (x + y), (x, y)) == 4
    with pytest.raises(ValidationError):
        numerator_degree(x - x, (x,))


def test_exact_evaluation():
    f = lambdify_exact(x / (x + y), (x, y))
    assert f(1, "1/2") == Fraction(2, 3) and f(Fraction(3, 4), Fraction(1, 4)) == Fraction(3, 4)
    with pytest.raises(ValidationError):
        f(1)
    with pytest.raises(ValidationError):
        lambdify_exact(sympy.sqrt(x), (x,))(2)


def test_exact_evaluation_of_a_large_rational():
    # Regression: sympy.nsimplify rewrites this rational as a product, which is not a Rational.
    x, y = sympy.symbols("x y")
    big = Fraction(-11958426982419582394129, 228045050615400947712)
    assert lambdify_exact(x / y, (x, y))(big.numerator, big.denominator) == big
