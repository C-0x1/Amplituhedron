from fractions import Fraction

import numpy as np
import pytest
import sympy

from amplituhedron.core.errors import DimensionError, ValidationError
from amplituhedron.core.types import is_exact_input, shape, to_exact, to_float, to_fraction, transpose


def test_to_fraction():
    assert to_fraction("3/7") == Fraction(3, 7)
    assert to_fraction(0.5) == Fraction(1, 2)
    assert to_fraction(0.1) == Fraction(3602879701896397, 36028797018963968)
    assert to_fraction(np.int64(4)) == 4 and to_fraction(np.float64(0.25)) == Fraction(1, 4)
    assert to_fraction(sympy.Rational(2, 3)) == Fraction(2, 3)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1 + 2j, "abc", None])
def test_to_fraction_rejects(bad):
    with pytest.raises(ValidationError):
        to_fraction(bad)


def test_to_exact_and_helpers():
    eye = to_exact(np.eye(2, dtype=int))
    assert eye == [[1, 0], [0, 1]] and all(isinstance(x, Fraction) for row in eye for x in row)
    assert to_exact(sympy.Matrix([[1, 2]])) == [[1, 2]]
    assert shape([[1, 2, 3], [4, 5, 6]]) == (2, 3)
    assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]
    assert to_float([["1/2"]]).tolist() == [[0.5]]
    assert is_exact_input([[1, "1/3"]]) and not is_exact_input([[1.0]])


@pytest.mark.parametrize("bad", [[[1, 2], [3]], [], [[]], 5, np.zeros(3)])
def test_bad_matrices(bad):
    with pytest.raises(DimensionError):
        to_exact(bad)
