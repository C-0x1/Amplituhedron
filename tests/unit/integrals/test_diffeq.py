import math

import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.integrals.diffeq import (
    EpsilonSystem,
    integrability_check,
    known_box_solution,
    massless_box_system,
    residual_order_by_order,
    solve_numerically,
)

EPS = sympy.Symbol("epsilon")


def test_known_solution_satisfies_the_equation():
    system = massless_box_system()
    assert system.size == 3 and len(system.letters) == 2 and integrability_check(system)
    residual = residual_order_by_order(system, known_box_solution(), 2)
    assert residual == [[0, 0, 0]] * 3
    assert residual_order_by_order(system, known_box_solution(1), 1) == [[0, 0, 0]] * 2


def test_a_wrong_solution_is_detected():
    system = massless_box_system()
    wrong = known_box_solution()
    wrong[2] = wrong[2] + EPS * sympy.log(system.variables[0])
    residual = residual_order_by_order(system, wrong, 2)
    assert residual[0] == [0, 0, 0] and residual[1][2] != 0


def test_numerical_solution_agrees_with_the_series():
    system = massless_box_system()
    eps = 0.01
    start = [-1.0, -1.0, 4 - math.pi**2 * eps**2]
    numeric = solve_numerically(system, start, 1.0, 3.0, eps)
    series = [float(e.subs({system.variables[0]: 3, EPS: eps})) for e in known_box_solution()]
    assert max(abs(a - b) for a, b in zip(numeric, series)) < 1e-4
    assert abs(numeric[0] + 3.0 ** (-eps)) < 1e-9 and numeric[1] == pytest.approx(-1.0)


def test_integrability_in_two_variables():
    x, y = sympy.symbols("x y", positive=True)
    commuting = EpsilonSystem((x, y, x + y), ([[1, 0], [0, 2]], [[3, 0], [0, 1]], [[1, 0], [0, 1]]))
    assert commuting.variables == (x, y) and integrability_check(commuting)
    clashing = EpsilonSystem((x, y), ([[0, 1], [0, 0]], [[0, 0], [1, 0]]))
    assert not integrability_check(clashing)


def test_errors():
    x, y = sympy.symbols("x y")
    with pytest.raises(ValidationError):
        EpsilonSystem((x,), ([[1]], [[2]]))
    with pytest.raises(ValidationError):
        EpsilonSystem((x, y), ([[1]], [[1, 0], [0, 1]]))
    two = EpsilonSystem((x, y), ([[1]], [[1]]))
    with pytest.raises(ValidationError):
        residual_order_by_order(two, [1], 1)
    with pytest.raises(ValidationError):
        solve_numerically(two, [1.0], 1.0, 2.0, 0.1)
    with pytest.raises(ValidationError):
        known_box_solution(3)
