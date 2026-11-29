import pytest
import sympy

from amplituhedron.algebraic.groebner import (
    eliminate,
    groebner_basis,
    hilbert_dimension_estimate,
    ideal_membership,
    twisted_cubic_implicit,
)
from amplituhedron.algebraic.plucker_ideal import plucker_polynomials, plucker_symbols
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status

t, x, y, z = sympy.symbols("t x y z")


def test_twisted_cubic():
    basis = twisted_cubic_implicit()
    assert any(sympy.expand(g - (x**2 - y)) == 0 or sympy.expand(g + (x**2 - y)) == 0 for g in basis)
    assert ideal_membership(z - x**3, basis, (x, y, z)) and ideal_membership(y - x**2, basis)
    assert not ideal_membership(z - x**2, basis, (x, y, z))
    assert all(g.subs({x: 3, y: 9, z: 27}) == 0 for g in basis)
    assert hilbert_dimension_estimate(basis, (x, y, z), (2, 4, 8)) == 1


def test_groebner_basis_result():
    result = groebner_basis([x * y - 1, x - y], (x, y), "lex")
    assert result.status is Status.EXACT and result.value == [x - y, y**2 - 1]
    details = result.provenance.details
    assert details["order"] == "lex" and details["size"] == 2 and details["seconds"] >= 0
    with pytest.raises(ValidationError):
        groebner_basis([], (x,))


def test_elimination():
    circle = eliminate([x - sympy.Rational(1, 2) * (t + 1 / t) * 0 - t, y - t**2], (t,), (x, y))
    assert circle == [x**2 - y]
    assert eliminate([x - t, y - t], (t,), (x, y)) == [x - y]


def test_plucker_ideal_of_gr24_is_principal_and_prime_at_a_point():
    p = plucker_symbols(2, 4)
    gens = list(p.values())
    relation = plucker_polynomials(2, 4)
    basis = groebner_basis(relation, gens).value
    assert len(basis) == 1 and ideal_membership(relation[0] * p[1, 2], relation, gens)
    assert not ideal_membership(p[1, 2] * p[3, 4], relation, gens)
    point = [1, 2, 3, 1, 1, sympy.Rational(-1, 1)]
    assert relation[0].subs(dict(zip(gens, point))) == 1 * (-1) - 2 * 1 + 3 * 1
    assert hilbert_dimension_estimate(relation, gens, point) == 5
