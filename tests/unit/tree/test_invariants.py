from fractions import Fraction
from math import comb

import pytest

from amplituhedron.core.errors import DegeneracyError, ValidationError
from amplituhedron.core.status import Status
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.invariants import (
    dual_volume_k1,
    euler_invariant,
    f_vector_invariant,
    invariant_catalogue,
    num_facets_invariant,
    triangulation_size,
    triangulation_size_provenance,
)


def test_triangulation_sizes():
    values = {(6, 1, 4): 3, (7, 1, 4): 6, (7, 2, 4): 6, (8, 2, 4): 20, (8, 1, 4): 10, (6, 2, 2): 6}
    assert all(triangulation_size(*key) == value for key, value in values.items())
    assert triangulation_size(6, 2, 1) == 10
    assert triangulation_size(9, 0, 4) == 1 == triangulation_size(9, 5, 4)
    assert [triangulation_size(n, 1, 4) for n in range(5, 10)] == [comb(n - 3, 2) for n in range(5, 10)]
    for bad in [(6, 2, 3), (5, 2, 4), (5, -1, 2)]:
        with pytest.raises(ValidationError):
            triangulation_size(*bad)


def test_parity_symmetry():
    for m in (2, 4):
        for n in range(m, 11):
            for k in range(n - m + 1):
                assert triangulation_size(n, k, m) == triangulation_size(n, n - k - m, m)


def test_provenance_and_catalogue():
    assert triangulation_size_provenance(4).references == ("EvenZoharLakrecTessler2021",)
    assert all(triangulation_size_provenance(m).status is Status.THEOREM for m in (1, 2, 4))
    with pytest.raises(ValidationError):
        triangulation_size_provenance(3)
    catalogue = invariant_catalogue()
    assert [row["name"] for row in catalogue][-1] == "dual_volume_k1"
    assert all(set(row) == {"name", "definition", "applicability", "status"} for row in catalogue)


def test_facets():
    assert num_facets_invariant(8, 1, 4) == 20 and num_facets_invariant(7, 3, 2) == 7
    assert num_facets_invariant(6, 2, 4) == 6 and num_facets_invariant(5, 1, 4) == 5
    with pytest.raises(ValidationError):
        num_facets_invariant(8, 2, 4)


def test_f_vector_and_euler():
    Z = moment_curve_data(range(1, 6), 4)
    fv = f_vector_invariant(2, 5, Z, 2)
    assert fv.value == [10, 20, 15, 5, 1] and fv.status is Status.EXPERIMENTAL
    assert euler_invariant(2, 5, Z, 2).value == 1
    polytope = f_vector_invariant(1, 6, moment_curve_data(range(6), 5), 4)
    assert polytope.value == [6, 15, 18, 9, 1] and polytope.status is Status.THEOREM


def test_dual_volume():
    Z = moment_curve_data(range(5), 3)
    assert dual_volume_k1([[15, 40, 130]], Z) == Fraction(13, 18000)
    assert dual_volume_k1([[5, 10, 30]], Z) == Fraction(7, 500)
    assert dual_volume_k1([[2, 2, 3]], moment_curve_data(range(3), 3)) == Fraction(4, 2 * 1 * 1) / 1
    with pytest.raises(DegeneracyError):
        dual_volume_k1([Z[0]], Z)
