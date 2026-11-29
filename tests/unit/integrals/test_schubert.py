from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError, DimensionError
from amplituhedron.integrals.schubert import (
    count_real_solutions,
    four_mass_discriminant,
    incidence,
    leading_singularity_one_loop,
    lines_meeting_four,
)
from amplituhedron.physics.dual_coordinates import cross_ratio
from amplituhedron.physics.momentum_twistors import positive_twistors, random_twistors


def four_lines(Z):
    return [[Z[0], Z[1]], [Z[2], Z[3]], [Z[4], Z[5]], [Z[6], Z[7]]]


def test_positive_twistors_have_two_real_solutions():
    Z = positive_twistors(8)
    result = leading_singularity_one_loop(Z, 2, 4, 6, 8)
    lines = four_lines(Z)
    assert result["discriminant"] > 0 and result["real"] and count_real_solutions(*lines) == 2
    assert len(result["solutions"]) == 2 and result == lines_meeting_four(*lines)
    for solution in result["solutions"]:
        assert all(incidence(solution, line) == 0 for line in lines)
    first, second = result["solutions"]
    assert sympy.Matrix(first + second).rank() == 4


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_discriminant_is_the_four_mass_discriminant_up_to_a_square(seed):
    Z = positive_twistors(8) if seed == 0 else random_twistors(8, seed)
    u, v = cross_ratio(Z, 2, 4, 6, 8), cross_ratio(Z, 4, 6, 8, 2)
    quotient = leading_singularity_one_loop(Z, 2, 4, 6, 8)["discriminant"] / four_mass_discriminant(u, v)
    assert quotient > 0 and sympy.sqrt(sympy.Rational(quotient.numerator, quotient.denominator)).is_Rational


def test_exact_rational_solutions():
    M1, M2 = [[1, 0, 1, 0], [0, 1, 0, 1]], [[1, 2, 0, 0], [0, 0, 1, 3]]
    lines = []
    for a, b in zip((0, 1, 2, 3), (1, 3, -1, 2)):
        on_first = [x + a * y for x, y in zip(*M1)]
        on_second = [x + b * y for x, y in zip(*M2)]
        lines.append([on_first, on_second])
    result = lines_meeting_four(*lines)
    assert result["exact"] and result["discriminant"] > 0 and count_real_solutions(*lines) == 2
    found = set()
    for solution in result["solutions"]:
        assert all(isinstance(v, Fraction) for row in solution for v in row)
        assert all(incidence(solution, line) == 0 for line in lines)
        found |= {
            name for name, M in (("first", M1), ("second", M2)) if sympy.Matrix(solution + M).rank() == 2
        }
    assert found == {"first", "second"}


def test_complex_solutions():
    lines = [
        [[-2, -2, -1, 1], [-1, 2, -2, 2]],
        [[-2, 2, -2, 0], [-1, 2, 1, 2]],
        [[0, 0, 0, 1], [0, 2, -2, 0]],
        [[-1, 2, -2, 1], [2, -1, -1, 1]],
    ]
    result = lines_meeting_four(*lines)
    assert result["discriminant"] < 0 and not result["real"] and count_real_solutions(*lines) == 0
    assert all(incidence(solution, line) == 0 for solution in result["solutions"] for line in lines)


def test_four_mass_discriminant_and_errors():
    ninth = Fraction(1, 9)
    assert four_mass_discriminant(ninth, ninth) == Fraction(7, 9) ** 2 - Fraction(4, 81) == Fraction(5, 9)
    assert four_mass_discriminant("1/4", "1/4") == 0
    e = [[int(i == j) for j in range(4)] for i in range(4)]
    with pytest.raises(DimensionError):
        lines_meeting_four([e[0]], [e[2], e[3]], [e[0], e[2]], [e[1], e[3]])
    with pytest.raises(DegeneracyError):
        lines_meeting_four([e[0], e[1]], [e[2], e[3]], [e[0], e[2]], [e[1], e[3]])
