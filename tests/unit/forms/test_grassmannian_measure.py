import pytest
import sympy

from amplituhedron.core.errors import DegeneracyError
from amplituhedron.forms.grassmannian_measure import (
    cell_dlog_form,
    check_top_form_dlog,
    cyclic_minor_product,
    gauge_fixed_measure_symbolic,
    top_form_function,
)
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.positroids.enumeration import enumerate_cells


@pytest.mark.parametrize("k,n", [(1, 3), (2, 4)])
def test_top_form_is_the_dlog_form(k, n):
    assert check_top_form_dlog(k, n)


def test_cyclic_minor_product():
    for k, n in [(2, 5), (3, 6), (1, 4)]:
        C = sample_positive(k, n, seed=k + n).matrix
        minors = maximal_minors(C)
        expected = 1
        for i in range(n):
            expected *= minors[tuple(sorted((i + t) % n + 1 for t in range(k)))]
        assert cyclic_minor_product(C) == sympy.Rational(expected.numerator, expected.denominator)
        assert top_form_function(C) > 0
    with pytest.raises(DegeneracyError):
        top_form_function([[1, 1, 0, 0], [0, 0, 1, 1]])


def test_forms_have_the_right_degree():
    for f in enumerate_cells(2, 4):
        form = cell_dlog_form(f)
        assert form.degree == f.dimension() == len(form.variables) and form.is_top_form
    assert cell_dlog_form((5, 6, 3, 4)).top_coefficient() == 1
    measure = gauge_fixed_measure_symbolic(2, 4)
    assert measure.degree == 4 and len(measure.variables) == 4
    a11, a12, a21, a22 = measure.variables
    expected = 1 / (a11 * a22 * (a11 * a22 - a12 * a21))
    assert (
        sympy.simplify(measure.top_coefficient() - expected) == 0
        or sympy.simplify(measure.top_coefficient() + expected) == 0
    )
