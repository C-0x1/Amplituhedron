r"""Residues of rational differential forms along simple poles.

Convention: :math:`\operatorname{Res}_{x = a} \left( \frac{dx}{x - a} \wedge \eta \right) = \eta|_{x = a}`,
that is, the differential of the variable is moved to the front before it is removed.  With this
convention the order of iterated residues matters up to sign.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.forms.calculus import pullback
from amplituhedron.forms.exterior import DifferentialForm

__all__ = ["iterated_residue", "leading_residues", "poles", "residue", "residue_along"]
__features__ = ("C3", "R26")


def _limit(coeff: Any, var: Any, at: Any) -> Any:
    """The value of ``(var - at) * coeff`` at ``var = at``; raises when the pole is not simple."""
    numerator, denominator = sympy.fraction(sympy.cancel(sympy.together((var - at) * coeff)))
    if sympy.simplify(denominator.subs(var, at)) == 0:
        raise ValidationError(f"the pole at {var} = {at} is not simple")
    return sympy.cancel(numerator.subs(var, at) / denominator.subs(var, at))


def residue(form: DifferentialForm, var: Any, at: Any = 0) -> DifferentialForm:
    """Residue of a form with a simple pole along ``var = at``, as a form in the other variables.

    Raises
    ------
    ValidationError
        If the pole is not simple, or a term without ``d var`` is singular there.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> residue(DifferentialForm((x, y), {(0, 1): 1 / (x * y)}), x)
    DifferentialForm((1/y) dy)
    """
    if var not in form.variables:
        raise ValidationError(f"{var} is not a variable of the form")
    position = form.variables.index(var)
    rest = form.variables[:position] + form.variables[position + 1 :]
    point = sympy.sympify(at)
    out: dict[tuple[int, ...], Any] = {}
    for idx, c in form.terms.items():
        if position not in idx:
            if _limit(c, var, point) != 0:
                raise ValidationError(f"a term without d{var} is singular at {var} = {point}")
            continue
        p = idx.index(position)
        new = tuple(i if i < position else i - 1 for i in idx if i != position)
        out[new] = out.get(new, 0) + (-1) ** p * _limit(c, var, point)
    return DifferentialForm(rest, out, max(form.degree - 1, 0))


def iterated_residue(form: DifferentialForm, pairs: Iterable[tuple[Any, Any]]) -> DifferentialForm:
    """Residues taken one after another along ``var = at`` for each pair, in order."""
    out = form
    for var, at in pairs:
        out = residue(out, var, at)
    return out


def residue_along(form: DifferentialForm, linear_expr: Any, solve_for: Any) -> DifferentialForm:
    """Residue along the hypersurface ``linear_expr = 0``.

    A new variable ``u = linear_expr`` replaces ``solve_for`` (in the same position); the result
    is the residue at ``u = 0`` in the remaining variables.
    """
    u = sympy.Dummy("u")
    solutions = sympy.solve(sympy.Eq(sympy.sympify(linear_expr), u), solve_for)
    if len(solutions) != 1:
        raise ValidationError(f"cannot solve {linear_expr} = u uniquely for {solve_for}")
    new_variables = tuple(u if v == solve_for else v for v in form.variables)
    return residue(pullback(form, new_variables, {solve_for: solutions[0]}), u, 0)


def poles(form: DifferentialForm) -> list[Any]:
    """Irreducible factors of the denominators of the coefficients (sorted by their text)."""
    found: dict[str, Any] = {}
    for c in form.terms.values():
        denominator = sympy.fraction(sympy.cancel(sympy.together(c)))[1]
        for factor, _power in sympy.factor_list(denominator)[1]:
            found[str(factor)] = factor
    return [found[key] for key in sorted(found)]


def leading_residues(form: DifferentialForm, orderings: Iterable[Sequence[tuple[Any, Any]]]) -> list[Any]:
    """Values of the iterated residues of a top form for each ordering of ``(var, at)`` pairs."""
    values = []
    for ordering in orderings:
        point = iterated_residue(form, ordering)
        if point.degree != 0:
            raise ValidationError("an ordering must remove every variable")
        values.append(point.terms.get((), sympy.Integer(0)))
    return values
