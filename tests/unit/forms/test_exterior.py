import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.forms.exterior import DifferentialForm, d_var, scalar, sort_sign, zero

x, y, z = sympy.symbols("x y z")
V = (x, y, z)
dx, dy, dz = (d_var(V, i) for i in range(3))


def test_wedge_is_antisymmetric():
    assert dx.wedge(dy) == -dy.wedge(dx) and dx.wedge(dx) == 0 and dx.wedge(dx) == zero(V, 2)
    assert dx.wedge(dy).wedge(dz) == dz.wedge(dx).wedge(dy) and (dx * dy) == dx.wedge(dy)
    assert dx.wedge(dy).wedge(dz).wedge(dx) == 0
    assert (
        sort_sign((2, 0, 1)) == (1, (0, 1, 2))
        and sort_sign((1, 0)) == (-1, (0, 1))
        and sort_sign((1, 1))[0] == 0
    )


def test_arithmetic_and_coefficients():
    form = 3 * dx.wedge(dy).wedge(dz)
    assert form.is_top_form and form.top_coefficient() == 3 and form.degree == 3
    two = x * dx.wedge(dy) + dy.wedge(dz) * y - dx.wedge(dy) * x
    assert two.terms == {(1, 2): y} and two.coefficient((2, 1)) == -y and two.coefficient((0, 1)) == 0
    assert (dx + zero(V, 1)) == dx and (zero(V, 1) + dx) == dx and (dx - dx) == 0
    assert scalar(V, x * y) == x * y and scalar(V, 0) == 0 and scalar(V, x) != y
    assert scalar(V, sympy.sin(x) ** 2 + sympy.cos(x) ** 2 - 1).is_zero()
    assert not dx.equals(d_var((x, y), 0)) and zero(V, 1).equals(zero(V, 2)) and dx != dy
    assert dx.__eq__("text") is NotImplemented


def test_text_output():
    assert (x * dx.wedge(dy)).to_latex() == "\\left(x\\right)\\, dx \\wedge dy" and zero(
        V, 1
    ).to_latex() == "0"
    assert scalar(V, x).to_latex() == "x" and repr(zero(V, 2)) == "DifferentialForm(0, degree=2)"
    assert repr(2 * dx) == "DifferentialForm((2) dx)"


def test_errors():
    with pytest.raises(ValidationError):
        DifferentialForm(V, {(1, 0): 1})
    with pytest.raises(ValidationError):
        DifferentialForm(V, {(0,): 1, (0, 1): 1})
    with pytest.raises(ValidationError):
        DifferentialForm(V, {(3,): 1})
    with pytest.raises(ValidationError):
        dx + dx.wedge(dy)
    with pytest.raises(ValidationError):
        dx + d_var((x, y), 0)
    with pytest.raises(ValidationError):
        dx.top_coefficient()
    with pytest.raises(TypeError):
        hash(dx)
