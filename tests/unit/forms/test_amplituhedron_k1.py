from fractions import Fraction

import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.status import Status
from amplituhedron.forms.amplituhedron_k1 import (
    facet_residue_check_m2,
    nmhv_from_r_invariants,
    omega_k1,
    omega_k1_symbolic,
)
from amplituhedron.forms.simplex import chart_symbols
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.invariants import dual_volume_k1

PENTAGON = moment_curve_data(range(5), 3)


def test_value_and_provenance():
    result = omega_k1((15, 40, 130), PENTAGON)
    assert result.value == Fraction(13, 18000) and result.status is Status.THEOREM
    assert result.provenance.references == ("ArkaniHamedBaiLam2017",)
    assert all(omega_k1((15, 40, 130), PENTAGON, ref).value == result.value for ref in range(1, 6))
    assert omega_k1((5, 10, 30), PENTAGON).value == Fraction(7, 500)
    with pytest.raises(DegeneracyError):
        omega_k1((5, 10, 30), PENTAGON, ref=1)
    assert dual_volume_k1([[5, 10, 30]], PENTAGON) == Fraction(7, 500)


def test_symbolic():
    y1, y2 = chart_symbols(2)
    expr = omega_k1_symbolic(PENTAGON)
    assert expr.subs({y1: 2, y2: 6}) == sympy.Rational(omega_k1((1, 2, 6), PENTAGON).value)


def test_r_invariants():
    for n in (6, 7, 8):
        Z = moment_curve_data(range(n), 5)
        Y = [sum((i + 2) * v for i, v in enumerate(col)) for col in zip(*Z)]
        assert nmhv_from_r_invariants(Y, Z) == omega_k1(Y, Z, ref=1).value > 0
    assert nmhv_from_r_invariants([6, 15, 55, 225, 979], moment_curve_data(range(6), 5)) == Fraction(
        13, 114048
    )
    with pytest.raises(ValidationError):
        nmhv_from_r_invariants((15, 40, 130), PENTAGON)


def test_edge_residues_are_interval_forms():
    assert all(facet_residue_check_m2(PENTAGON, i) for i in range(1, 6))
    quad = [[1, 0, 0], [1, 2, 0], [1, 2, 1], [1, 0, 3]]
    assert all(facet_residue_check_m2(quad, i) for i in range(1, 5))
    assert facet_residue_check_m2(random_positive_data(4, 3, seed=2, method="moment"), 2)
    with pytest.raises(ValidationError):
        facet_residue_check_m2(random_positive_data(4, 3, seed=2), 2)
    with pytest.raises(ValidationError):
        facet_residue_check_m2(PENTAGON, 6)
