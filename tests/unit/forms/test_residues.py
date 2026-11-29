from itertools import permutations

import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.forms.exterior import DifferentialForm
from amplituhedron.forms.residues import iterated_residue, leading_residues, poles, residue, residue_along
from amplituhedron.forms.simplex import interval_form, standard_simplex_form

x, y, z = sympy.symbols("x y z")


def test_basic_residues():
    assert residue(DifferentialForm((x,), {(0,): 1 / x}), x) == 1
    square = DifferentialForm((x, y), {(0, 1): 1 / (x * y)})
    assert residue(square, x) == DifferentialForm((y,), {(0,): 1 / y})
    assert iterated_residue(square, [(x, 0), (y, 0)]) == 1
    assert iterated_residue(square, [(y, 0), (x, 0)]) == -1
    assert residue(DifferentialForm((x,), {(0,): 1 / (x - 2)}), x, at=2) == 1
    assert residue(DifferentialForm((x, y), {(1,): x}), x) == 0


def test_non_simple_poles_are_rejected():
    with pytest.raises(ValidationError):
        residue(DifferentialForm((x,), {(0,): 1 / x**2}), x)
    with pytest.raises(ValidationError):
        residue(DifferentialForm((x, y), {(1,): 1 / x}), x)
    with pytest.raises(ValidationError):
        residue(DifferentialForm((x,), {(0,): 1 / x}), y)


def test_triangle():
    triangle = standard_simplex_form((x, y))
    assert residue(triangle, x) == interval_form(y, 0, 1)
    assert residue(triangle, y) == -interval_form(x, 0, 1)
    assert residue_along(triangle, 1 - x - y, y) == interval_form(x, 0, 1)
    assert residue_along(triangle, 1 - x - y, x) == -interval_form(y, 0, 1)
    corners = [[(x, 0), (y, 0)], [(y, 0), (x, 0)], [(x, 0), (y, 1)], [(y, 0), (x, 1)]]
    assert leading_residues(triangle, corners) == [1, -1, -1, 1]
    hypotenuse = residue_along(triangle, 1 - x - y, y)
    assert [residue(hypotenuse, x, at) for at in (0, 1)] == [1, -1]
    assert {str(p) for p in poles(triangle)} == {"x", "y", "x + y - 1"}
    with pytest.raises(ValidationError):
        leading_residues(triangle, [[(x, 0)]])
    with pytest.raises(ValidationError):
        residue_along(triangle, x**2 - y**2 - 1, x)


def test_all_vertex_residues_of_a_tetrahedron_are_signs():
    form = standard_simplex_form((x, y, z))
    values = leading_residues(form, [[(v, 0) for v in order] for order in permutations((x, y, z))])
    assert sorted(values) == [-1, -1, -1, 1, 1, 1]
