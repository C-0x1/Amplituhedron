from fractions import Fraction

import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.forms.amplituhedron_k1 import omega_k1
from amplituhedron.forms.simplex import simplex_function
from amplituhedron.physics.r_invariants import (
    cyclic_invariance,
    nmhv_tree,
    nmhv_tree_bcfw,
    num_bcfw_terms,
    r_invariant,
    six_term_identity,
)
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data

SIX = moment_curve_data(range(6), 5)
Y6 = (6, 15, 55, 225, 979)


def interior_point(Z):
    return [sum((i + 2) * v for i, v in enumerate(col)) for col in zip(*Z)]


def test_reference_values():
    assert (
        r_invariant(Y6, SIX, 1, 2, 3, 4, 5)
        == Fraction(1, 1368576)
        == simplex_function(Y6, SIX, (1, 2, 3, 4, 5))
    )
    assert r_invariant(Y6, SIX, 2, 1, 3, 4, 5) == -Fraction(1, 1368576)
    assert r_invariant(Y6, SIX, 2, 3, 4, 5, 1) == Fraction(1, 1368576)
    assert nmhv_tree(Y6, SIX) == Fraction(13, 114048) == nmhv_tree_bcfw(Y6, SIX)
    assert six_term_identity(Y6, SIX, (1, 2, 3, 4, 5, 6)) == 0


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_three_formulas_agree(n):
    for Z in (moment_curve_data(range(1, n + 1), 5), random_positive_data(n, 5, seed=n, method="moment")):
        Y = interior_point(Z)
        value = nmhv_tree(Y, Z)
        assert value == nmhv_tree_bcfw(Y, Z) == omega_k1(Y, Z).value and value > 0


def test_identities():
    Z = moment_curve_data(range(1, 8), 5)
    Y = interior_point(Z)
    assert cyclic_invariance(Y, Z)
    assert (
        six_term_identity(Y, Z, (1, 2, 4, 5, 6, 7)) == 0 and six_term_identity(Y, Z, (7, 3, 1, 2, 5, 4)) == 0
    )
    assert num_bcfw_terms(8, 1) == 10 and num_bcfw_terms(8, 2) == 20
    assert [num_bcfw_terms(n, 1) for n in (5, 6, 7)] == [1, 3, 6]


def test_errors():
    with pytest.raises(ValidationError):
        r_invariant((1, 2, 3), moment_curve_data(range(5), 3), 1, 2, 3, 4, 5)
    with pytest.raises(DegeneracyError):
        r_invariant(SIX[0], SIX, 1, 2, 3, 4, 5)
    with pytest.raises(ValidationError):
        six_term_identity(Y6, SIX, (1, 2, 3, 4, 5, 5))
    with pytest.raises(ValidationError):
        nmhv_tree_bcfw((1, 2, 3, 4, 5), SIX[:4])
