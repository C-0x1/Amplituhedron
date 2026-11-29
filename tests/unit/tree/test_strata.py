import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.tree.cyclic_polytope import f_vector
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.strata import (
    CandidateStratum,
    candidate_strata,
    euler_characteristic,
    grassmannian_strata,
    polytope_strata,
    strata_report,
)


def counts(strata):
    return [len(strata[d]) for d in sorted(strata)]


def test_polytope_strata():
    strata = polytope_strata(6, 4)
    assert counts(strata) == [6, 15, 18, 9] and euler_characteristic(strata) == 0
    assert euler_characteristic(polytope_strata(6, 4, include_interior=True)) == 1
    assert euler_characteristic(polytope_strata(7, 3, include_interior=True)) == 1
    report = strata_report(1, 6, moment_curve_data(range(6), 5), 4)
    assert report.status is Status.THEOREM and report.value["f_vector"] == [6, 15, 18, 9, 1]
    assert report.value["euler_characteristic"] == 1


def test_grassmannian_strata():
    strata = grassmannian_strata(2, 4)
    assert counts(strata) == [6, 12, 10, 4, 1] and euler_characteristic(strata) == 1
    report = strata_report(2, 4, moment_curve_data(range(4), 4), 2)
    assert report.status is Status.EXACT and report.value["f_vector"] == [6, 12, 10, 4, 1]


@pytest.mark.parametrize("n,m", [(6, 2), (6, 4), (7, 3)])
def test_candidates_reproduce_cyclic_polytopes(n, m):
    strata = candidate_strata(1, n, moment_curve_data(range(1, n + 1), m + 1), m)
    assert counts(strata) == [*f_vector(n, m), 1]
    vertices = sorted(s.representative.coloops()[0] for s in strata[0])
    assert vertices == list(range(1, n + 1))


@pytest.mark.parametrize("k,n,m", [(2, 4, 2), (3, 5, 2)])
def test_candidates_reproduce_positroid_cells(k, n, m):
    strata = candidate_strata(k, n, random_positive_data(n, n, seed=4), m)
    exact = grassmannian_strata(k, n)
    assert {d: sorted(s.representative for s in items) for d, items in strata.items()} == exact


def test_candidate_strata_m2():
    Z = moment_curve_data(range(1, 6), 4)
    strata = candidate_strata(2, 5, Z, 2)
    assert counts(strata) == [10, 20, 15, 5, 1] and euler_characteristic(strata) == 1
    assert all(isinstance(s, CandidateStratum) and s.dimension == 3 for s in strata[3])
    assert sorted(s.vanishing for s in strata[3]) == [((1, 2),), ((2, 3),), ((3, 4),), ((4, 5),), ((5, 1),)]
    assert all(s.representative.dimension() == 4 for s in strata[3])
    assert all(s.parents == 2 for s in strata[2]) and strata[4][0].representative.values == (3, 4, 5, 6, 7)
    report = strata_report(2, 5, random_positive_data(5, 4, seed=6), 2)
    assert report.status is Status.EXPERIMENTAL and report.value["f_vector"] == [10, 20, 15, 5, 1]
    assert "LukowskiMoerman2021" in report.provenance.references
    assert any("m = 4" in text and "conjectural" in text for text in report.provenance.assumptions)


def test_published_face_numbers_of_a622():
    strata = candidate_strata(2, 6, moment_curve_data(range(1, 7), 4), 2)
    assert counts(strata) == [15, 30, 21, 6, 1] and euler_characteristic(strata) == 1


def test_unsupported_parameters():
    with pytest.raises(ValidationError):
        candidate_strata(2, 5, moment_curve_data(range(1, 6), 3), 1)
