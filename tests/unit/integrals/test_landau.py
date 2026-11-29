import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.integrals.landau import (
    alpha_solution,
    bubble_thresholds,
    cayley_matrix,
    is_physical,
    landau_report,
    leading_landau_polynomial,
    massless_box_singularities,
    triangle_anomalous_threshold,
)

s, t = sympy.symbols("s t")


def test_bubble_thresholds():
    assert bubble_thresholds(1, 2) == {9, 1}
    physical = {}
    for value in (9, 1):
        alphas = alpha_solution(cayley_matrix([1, 4], {(1, 2): value}))
        assert sum(alphas) == 1
        physical[value] = is_physical(alphas)
    assert physical == {9: True, 1: False}
    m1, m2 = sympy.symbols("m1 m2", positive=True)
    assert bubble_thresholds(m1, m2) == {sympy.expand((m1 + m2) ** 2), sympy.expand((m1 - m2) ** 2)} or {
        sympy.factor(r) for r in bubble_thresholds(m1, m2)
    } == {(m1 + m2) ** 2, (m1 - m2) ** 2}


def test_massless_box():
    assert sympy.expand(massless_box_singularities() - s**2 * t**2 / 16) == 0
    assert massless_box_singularities(2, 3) == sympy.Rational(9, 4) and massless_box_singularities(0, 3) == 0
    Y = cayley_matrix([0, 0, 0, 0], {(1, 3): s, (2, 4): t})
    assert (
        Y[0, 2] == -s / 2
        and Y[1, 3] == -t / 2
        and Y == Y.T
        and leading_landau_polynomial(Y) == s**2 * t**2 / 16
    )


def test_triangle_anomalous_threshold():
    m, M = sympy.symbols("m M", positive=True)
    roots = triangle_anomalous_threshold(m, M)
    assert 0 in roots and any(sympy.simplify(r - (4 * M**2 - M**4 / m**2)) == 0 for r in roots)
    numeric = triangle_anomalous_threshold(1, sympy.Rational(3, 2))
    assert sympy.Rational(63, 16) in numeric
    assert triangle_anomalous_threshold() == roots


def test_reports():
    for kind in ("bubble", "triangle", "box"):
        report = landau_report(kind)
        assert report.status is Status.EXACT and report.value["kind"] == kind and report.value["singular"]
        assert sympy.simplify(report.value["polynomial"] - report.value["cayley_matrix"].det()) == 0
    with pytest.raises(ValidationError):
        landau_report("pentagon")


def test_errors():
    with pytest.raises(ValidationError):
        cayley_matrix([1, 1], {(2, 1): s})
    with pytest.raises(ValidationError):
        alpha_solution(sympy.eye(2))
    with pytest.raises(ValidationError):
        alpha_solution(sympy.Matrix([[1, 1], [1, 1]]))
