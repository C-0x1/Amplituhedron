import pytest
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.forms.calculus import contract, d, dlog, pullback, volume_form, wedge_all
from amplituhedron.forms.exterior import d_var, scalar

x, y, z, r, t = sympy.symbols("x y z r t")
V = (x, y, z)
dx, dy, dz = (d_var(V, i) for i in range(3))


def test_d_squared_is_zero():
    f = scalar(V, x**2 * y + sympy.sin(z))
    assert d(f) == 2 * x * y * dx + x**2 * dy + sympy.cos(z) * dz
    assert d(d(f)) == 0 and d(d(x * y * dz + z**3 * dx)) == 0
    assert d(volume_form(V)) == 0 and d(volume_form(V)).degree == 4


def test_leibniz_rule():
    g = x * y + z**2
    alpha = y * dx + sympy.exp(x) * dz
    assert d(alpha * g) == d(scalar(V, g)).wedge(alpha) + g * d(alpha)


def test_pullback_to_polar_coordinates():
    area = d_var((x, y), 0).wedge(d_var((x, y), 1))
    polar = pullback(area, (r, t), {x: r * sympy.cos(t), y: r * sympy.sin(t)})
    assert polar == r * d_var((r, t), 0).wedge(d_var((r, t), 1))
    partial = pullback(x * d_var((x, y), 1), (x, t), {y: x * t})
    assert partial == x * t * d_var((x, t), 0) + x**2 * d_var((x, t), 1)
    with pytest.raises(ValidationError):
        pullback(area, (r, t), {x: r})


def test_pullback_commutes_with_d():
    form = x * y * d_var((x, y), 0)
    rules = {x: r**2 + t, y: r * t}
    assert pullback(d(form), (r, t), rules) == d(pullback(form, (r, t), rules))


def test_dlog():
    P = (x, y)
    assert dlog(P, x * y) == dlog(P, x) + dlog(P, y)
    assert d(dlog(P, x**2 + y)) == 0
    assert wedge_all([dlog(P, x), dlog(P, y)]).top_coefficient() == 1 / (x * y)
    with pytest.raises(ValidationError):
        wedge_all([])


def test_contraction():
    omega = volume_form(V)
    assert contract(omega, 0) == dy.wedge(dz) and contract(omega, 1) == -dx.wedge(dz)
    assert contract(contract(omega, 0), 1) == dz and contract(dx, 1) == 0
    alpha, beta = x * dx + dy, dy.wedge(dz) * z
    lhs = contract(alpha.wedge(beta), 1)
    assert lhs == contract(alpha, 1) * beta - alpha.wedge(contract(beta, 1))
    with pytest.raises(ValidationError):
        contract(scalar(V, x), 0)
