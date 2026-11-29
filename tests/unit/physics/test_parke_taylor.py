import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.physics.kinematics import Kinematics, four_point_example, random_kinematics
from amplituhedron.physics.parke_taylor import anti_mhv_amplitude, mhv_amplitude, mhv_symbolic, pt_factor


def test_four_point_formula():
    kin = four_point_example()
    expected = kin.angle(1, 2) ** 3 / (kin.angle(2, 3) * kin.angle(3, 4) * kin.angle(4, 1))
    assert mhv_amplitude(kin, 1, 2) == expected
    assert mhv_amplitude(kin, 1, 2) == anti_mhv_amplitude(kin, 3, 4)
    assert mhv_amplitude(kin, 1, 3) == anti_mhv_amplitude(kin, 2, 4)


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_orderings(n):
    kin = random_kinematics(n, seed=n)
    order = tuple(range(1, n + 1))
    assert pt_factor(kin) == pt_factor(kin, order) == pt_factor(kin, order[2:] + order[:2])
    assert pt_factor(kin, order[::-1]) == (-1) ** n * pt_factor(kin)
    assert mhv_amplitude(kin, 2, 4) == kin.angle(2, 4) ** 4 * pt_factor(kin)
    swapped = (2, 1, *order[2:])
    assert mhv_amplitude(kin, 1, 2, swapped) == kin.angle(1, 2) ** 4 * pt_factor(kin, swapped)


def test_symbolic():
    expr = mhv_symbolic(4, 1, 2)
    a = {(p, q): sympy.Symbol(f"a_{p}_{q}") for p in range(1, 5) for q in range(p + 1, 5)}
    assert sympy.simplify(expr + a[1, 2] ** 3 / (a[2, 3] * a[3, 4] * a[1, 4])) == 0
    kin = four_point_example()
    values = {
        s: sympy.Rational(kin.angle(p, q).numerator, kin.angle(p, q).denominator) for (p, q), s in a.items()
    }
    assert expr.subs(values) == sympy.Rational(mhv_amplitude(kin, 1, 2))


def test_errors():
    kin = random_kinematics(5, 1)
    with pytest.raises(ValidationError):
        pt_factor(kin, (1, 2, 3, 4))
    collinear = Kinematics(((1, 0), (2, 0), (0, 1), (1, 1)), ((1, 2), (0, 1), (3, 1), (1, 1)))
    with pytest.raises(DegeneracyError):
        pt_factor(collinear)
    square_zero = Kinematics(((1, 0), (1, 1), (0, 1), (2, 1)), ((1, 2), (2, 4), (3, 1), (1, 1)))
    with pytest.raises(DegeneracyError):
        anti_mhv_amplitude(square_zero, 1, 3)
