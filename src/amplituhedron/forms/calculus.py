"""Exterior calculus: derivative, logarithmic forms, pullbacks and contractions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.forms.exterior import DifferentialForm, scalar, sort_sign

__all__ = ["contract", "d", "dlog", "pullback", "volume_form", "wedge_all"]


def d(form: DifferentialForm) -> DifferentialForm:
    """Exterior derivative.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> d(scalar((x, y), x**2 * y))
    DifferentialForm((2*x*y) dx + (x**2) dy)
    """
    out: dict[tuple[int, ...], Any] = {}
    for idx, c in form.terms.items():
        for j, var in enumerate(form.variables):
            sign, new = sort_sign((j, *idx))
            if sign:
                out[new] = out.get(new, 0) + sign * sympy.diff(c, var)
    return DifferentialForm(form.variables, out, form.degree + 1)


def dlog(variables: Sequence[Any], expr: Any) -> DifferentialForm:
    """The logarithmic 1-form ``d(expr) / expr``."""
    e = sympy.sympify(expr)
    return d(scalar(variables, e)) * (1 / e)


def wedge_all(forms: Iterable[DifferentialForm]) -> DifferentialForm:
    """Exterior product of a non-empty sequence of forms, in order."""
    items = list(forms)
    if not items:
        raise ValidationError("wedge_all needs at least one form")
    out = items[0]
    for form in items[1:]:
        out = out.wedge(form)
    return out


def volume_form(variables: Sequence[Any]) -> DifferentialForm:
    """The form ``dx_0 ^ ... ^ dx_{n-1}``."""
    return DifferentialForm(variables, {tuple(range(len(tuple(variables)))): 1})


def pullback(
    form: DifferentialForm, new_variables: Sequence[Any], substitution: Mapping[Any, Any]
) -> DifferentialForm:
    """Pull a form back along the map ``old variable -> expression in the new variables``.

    Old variables missing from ``substitution`` must themselves be among the new variables.
    """
    new = tuple(new_variables)
    images = []
    for var in form.variables:
        if var in substitution:
            images.append(sympy.sympify(substitution[var]))
        elif var in new:
            images.append(var)
        else:
            raise ValidationError(f"no substitution given for the variable {var}")
    rules = dict(zip(form.variables, images))
    differentials = [d(scalar(new, image)) for image in images]
    out = DifferentialForm(new, {}, form.degree)
    for idx, c in form.terms.items():
        term = scalar(new, c.subs(rules, simultaneous=True))
        for i in idx:
            term = term.wedge(differentials[i])
        out = out + term
    return out


def contract(form: DifferentialForm, i: int) -> DifferentialForm:
    """Interior product with the coordinate vector field of the variable at position ``i``."""
    if form.degree == 0:
        raise ValidationError("a 0-form cannot be contracted")
    out: dict[tuple[int, ...], Any] = {}
    for idx, c in form.terms.items():
        if i in idx:
            p = idx.index(i)
            rest = idx[:p] + idx[p + 1 :]
            out[rest] = out.get(rest, 0) + (-1) ** p * c
    return DifferentialForm(form.variables, out, form.degree - 1)
