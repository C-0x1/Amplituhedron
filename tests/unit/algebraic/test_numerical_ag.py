import mpmath
import pytest
import sympy

from amplituhedron.algebraic.numerical_ag import (
    exact_vs_numeric_roots,
    jacobian_rank_at,
    local_dimension,
    newton_refine,
    random_solutions_univariate,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status

x, y, z = sympy.symbols("x y z")


def test_jacobian_rank_and_local_dimension():
    sphere = [x**2 + y**2 + z**2 - 1]
    assert (
        jacobian_rank_at(sphere, (x, y, z), (1, 0, 0)) == 1
        and local_dimension(sphere, (x, y, z), (1, 0, 0)) == 2
    )
    cone = [x**2 + y**2 - z**2]
    assert (
        local_dimension(cone, (x, y, z), (0, 0, 0)) == 3 and local_dimension(cone, (x, y, z), (3, 4, 5)) == 2
    )
    curve = [y - x**2, z - x**3]
    assert local_dimension(curve, (x, y, z), ("1/2", "1/4", "1/8")) == 1
    assert jacobian_rank_at([], (x,), (1,)) == 0
    with pytest.raises(ValidationError):
        jacobian_rank_at(sphere, (x, y, z), (1, 0))
    with pytest.raises(ValidationError):
        jacobian_rank_at([sympy.sqrt(x) - y], (x, y), (2, 1))


def test_newton_refinement():
    root = newton_refine([x**2 - 2], (x,), [1.4], steps=8, digits=40)
    with mpmath.workdps(40):
        assert abs(root[0] - mpmath.sqrt(2)) < mpmath.mpf(10) ** -35
    square = newton_refine([x**2 + y**2 - 1, x - y], (x, y), [0.7, 0.7], digits=30)
    with mpmath.workdps(30):
        assert (
            abs(square[0] - 1 / mpmath.sqrt(2)) < mpmath.mpf(10) ** -25 and abs(square[0] - square[1]) < 1e-25
        )
    over = newton_refine([x - 1, y - 2, x + y - 3], (x, y), [0.5, 2.5], digits=20)
    assert abs(over[0] - 1) < 1e-15 and abs(over[1] - 2) < 1e-15
    under = newton_refine([x**2 + y**2 - 1], (x, y), [1.2, 0.1], digits=20)
    assert abs(under[0] ** 2 + under[1] ** 2 - 1) < 1e-15
    with pytest.raises(ValidationError):
        newton_refine([x - 1], (x, y), [0.5])


def test_roots():
    result = exact_vs_numeric_roots(x**3 - 2)
    assert (
        result.status is Status.NUMERIC
        and result.value["max_difference"] < 1e-12
        and result.value["degree"] == 3
    )
    roots = random_solutions_univariate(x**2 - 3 * x + 2)
    assert [round(r.real, 9) for r in roots["exact"]] == [1.0, 2.0] and len(roots["numeric"]) == 2
    assert exact_vs_numeric_roots(x**4 + 1).value["max_difference"] < 1e-12
    for bad in (x * y - 1, sympy.Integer(3) + 0 * x):
        with pytest.raises(ValidationError):
            random_solutions_univariate(bad)
