import pytest

from amplituhedron.core.status import Status
from amplituhedron.forms.simplex import simplex_function_symbolic
from amplituhedron.forms.validation import (
    no_spurious_poles,
    positive_inside,
    triangulation_independent,
    validate_polygon_form,
    validation_suite,
)
from amplituhedron.tree.external_data import moment_curve_data

TRIANGLE = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
QUAD = [[1, 0, 0], [1, 2, 0], [1, 2, 1], [1, 0, 3]]
PENTAGON = moment_curve_data(range(5), 3)


@pytest.mark.parametrize("Z", [TRIANGLE, QUAD, PENTAGON])
def test_polygon_recursion(Z):
    result = validate_polygon_form(Z)
    assert result.status is Status.EXACT and result.value["valid"]
    assert len(result.value["edges"]) == len(Z) and len(result.value["leading_residues"]) == 2 * len(Z)
    values = list(result.value["leading_residues"].values())
    assert sorted(values) == [-1] * len(Z) + [1] * len(Z)


def test_spurious_poles():
    assert no_spurious_poles(PENTAGON) and no_spurious_poles(QUAD)
    assert not no_spurious_poles(PENTAGON, simplex_function_symbolic(PENTAGON, (1, 3, 4)))
    assert no_spurious_poles(PENTAGON, simplex_function_symbolic(PENTAGON, (1, 2, 3)) * 0 + 1)
    assert no_spurious_poles(moment_curve_data(range(5), 4))


def test_positivity_and_independence():
    assert positive_inside(PENTAGON, samples=20) and positive_inside(
        moment_curve_data(range(6), 5), samples=5
    )
    reversed_orientation = [PENTAGON[0], *PENTAGON[:0:-1]]
    assert not positive_inside(reversed_orientation, samples=3)
    assert triangulation_independent((15, 40, 130), PENTAGON) and triangulation_independent(
        (5, 10, 30), PENTAGON
    )


def test_suite():
    polygon = validation_suite(PENTAGON, samples=10)
    assert polygon.status is Status.NUMERIC and polygon.value["passed"] and polygon.value["polygon_recursion"]
    solid = validation_suite(moment_curve_data(range(5), 4), samples=5)
    assert solid.value["passed"] and "polygon_recursion" not in solid.value
