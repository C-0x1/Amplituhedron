import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.from_matrix import affine_from_matrix
from amplituhedron.tree.cyclic_polytope import gale_facets
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.facets import facet_incidence, facet_labels, is_boundary_cell, vanishing_facets

Z5 = moment_curve_data(range(1, 6), 4)


def test_facet_labels():
    assert facet_labels(5, 2, 2) == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]
    assert len(facet_labels(6, 2, 4)) == 9 and len(facet_labels(8, 3, 4)) == 20
    assert facet_labels(6, 1, 4) == gale_facets(6, 4)
    with pytest.raises(ValidationError):
        facet_labels(6, 2, 3)


def test_cells_on_facets():
    for i in range(1, 5):
        rows = [[int(j == i) for j in range(1, 6)], [int(j == i + 1) for j in range(1, 6)]]
        assert (i, i + 1) in vanishing_facets(affine_from_matrix(rows), Z5, 2)
    f = affine_from_matrix([[1, 2, 0, 0, 0], [0, 0, 1, 3, 5]])
    assert vanishing_facets(f, Z5, 2) == [(1, 2)] and is_boundary_cell(f, Z5, 2)
    g = affine_from_matrix([[1, 0, 0, 0, -2], [0, 1, 3, 5, 0]])
    assert vanishing_facets(g, Z5, 2) == [(5, 1)]


def test_top_cell_has_no_vanishing_facets():
    assert vanishing_facets((3, 4, 5, 6, 7), Z5, 2) == [] and not is_boundary_cell((3, 4, 5, 6, 7), Z5, 2)
    Z6 = moment_curve_data(range(1, 7), 5)
    assert vanishing_facets((2, 3, 4, 5, 6, 7), Z6, 4) == []
    assert vanishing_facets(affine_from_matrix([[0, 1, 1, 1, 1, 1]]), Z6, 4) == []
    assert vanishing_facets(affine_from_matrix([[0, 1, 1, 1, 1, 0]]), Z6, 4) == [(2, 3, 4, 5)]
    assert vanishing_facets(affine_from_matrix([[0, 0, 1, 1, 1, 0]]), Z6, 4) == [(2, 3, 4, 5), (3, 4, 5, 6)]


def test_incidence():
    table = facet_incidence(2, 5, Z5, 2)
    assert list(table) == facet_labels(5, 2, 2) and all(len(cells) >= 1 for cells in table.values())
    assert all(f.dimension() >= 3 for cells in table.values() for f in cells)
