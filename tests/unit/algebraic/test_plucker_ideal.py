import pytest
import sympy

from amplituhedron.algebraic.plucker_ideal import (
    extended_symbol,
    ideal_contains_point,
    plucker_polynomials,
    plucker_symbols,
    three_term_polynomials,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng, random_fraction_matrix
from amplituhedron.grassmannian.dimension import num_three_term_relations
from amplituhedron.grassmannian.minors import maximal_minors


def test_single_relation_of_gr24():
    p = plucker_symbols(2, 4)
    expected = p[1, 2] * p[3, 4] - p[1, 3] * p[2, 4] + p[1, 4] * p[2, 3]
    assert three_term_polynomials(2, 4) == [expected] == plucker_polynomials(2, 4)
    assert len(p) == 6 and str(p[1, 2]) == "p_1_2"


def test_counts():
    assert len(three_term_polynomials(2, 5)) == 5 == num_three_term_relations(2, 5)
    assert len(three_term_polynomials(3, 6)) == num_three_term_relations(3, 6) == 30
    assert three_term_polynomials(1, 4) == [] and plucker_polynomials(1, 3) == []
    quadrics = plucker_polynomials(3, 6)
    gens = list(plucker_symbols(3, 6).values())
    monomials = sorted({m for q in quadrics for m in sympy.Poly(q, *gens).monoms()})
    rows = [[sympy.Poly(q, *gens).coeff_monomial(m) for m in monomials] for q in quadrics]
    assert len(quadrics) == 45 and sympy.Matrix(rows).rank() == 35
    assert set(three_term_polynomials(2, 5)) == set(plucker_polynomials(2, 5))
    assert set(three_term_polynomials(3, 6)) < set(plucker_polynomials(3, 6))


def test_antisymmetric_extension():
    p = plucker_symbols(3, 5)
    assert extended_symbol((2, 1, 3)) == -p[1, 2, 3] and extended_symbol((3, 1, 2)) == p[1, 2, 3]
    assert extended_symbol((1, 1, 2)) == 0


@pytest.mark.parametrize("k,n", [(2, 5), (3, 6)])
def test_plucker_vectors_lie_on_the_ideal(k, n):
    C = random_fraction_matrix(make_rng(k + n), k, n)
    point = maximal_minors(C)
    assert ideal_contains_point(plucker_polynomials(k, n), point)
    assert ideal_contains_point(three_term_polynomials(k, n), point)
    moved = dict(point)
    first = next(iter(moved))
    moved[first] += 1
    assert not ideal_contains_point(plucker_polynomials(k, n), moved)


def test_errors():
    with pytest.raises(ValidationError):
        plucker_symbols(3, 3)
    with pytest.raises(ValidationError):
        ideal_contains_point([sympy.Symbol("p_1_2") + sympy.Symbol("q")], {(1, 2): 1})
