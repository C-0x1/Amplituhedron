"""Differential forms with symbolic coefficients.

A form is stored as a dictionary from strictly increasing index tuples (positions in the tuple
of variables) to sympy coefficients, so that the entry ``(0, 2): c`` stands for ``c dx_0 ^ dx_2``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError

__all__ = ["DifferentialForm", "d_var", "scalar", "sort_sign", "zero"]
__features__ = ("R25",)


def sort_sign(indices: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    """Sign of the permutation sorting ``indices`` and the sorted tuple; the sign is 0 on repeats."""
    items = list(indices)
    if len(set(items)) != len(items):
        return 0, tuple(sorted(items))
    sign = 1
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i] > items[j]:
                sign = -sign
    return sign, tuple(sorted(items))


class DifferentialForm:
    """A homogeneous differential form in the given variables.

    Parameters
    ----------
    variables
        The coordinates, in a fixed order.
    terms
        Coefficients keyed by strictly increasing index tuples; zero coefficients are dropped.
    degree
        Degree of the form; needed only when there are no terms.

    Examples
    --------
    >>> import sympy
    >>> x, y = sympy.symbols("x y")
    >>> dx, dy = d_var((x, y), 0), d_var((x, y), 1)
    >>> dx.wedge(dy) == -dy.wedge(dx), dx.wedge(dx) == 0
    (True, True)
    """

    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self, variables: Sequence[Any], terms: Mapping[tuple[int, ...], Any], degree: int | None = None
    ) -> None:
        self.variables: tuple[Any, ...] = tuple(variables)
        cleaned: dict[tuple[int, ...], Any] = {}
        degrees = set() if degree is None else {degree}
        for key, value in terms.items():
            idx = tuple(key)
            if list(idx) != sorted(set(idx)) or any(not 0 <= i < len(self.variables) for i in idx):
                raise ValidationError(f"{idx} is not a strictly increasing tuple of variable positions")
            degrees.add(len(idx))
            coeff = sympy.sympify(value)
            if coeff != 0:
                cleaned[idx] = coeff
        if len(degrees) > 1:
            raise ValidationError("all terms of a form must have the same degree")
        self.terms = cleaned
        self.degree: int = degrees.pop() if degrees else 0

    def _check(self, other: DifferentialForm) -> None:
        if self.variables != other.variables:
            raise ValidationError("the two forms use different variables")

    def __add__(self, other: DifferentialForm) -> DifferentialForm:
        self._check(other)
        if self.degree != other.degree and self.terms and other.terms:
            raise ValidationError("cannot add forms of different degrees")
        out = dict(self.terms)
        for idx, c in other.terms.items():
            out[idx] = out.get(idx, 0) + c
        return DifferentialForm(self.variables, out, self.degree if self.terms else other.degree)

    def __neg__(self) -> DifferentialForm:
        return DifferentialForm(self.variables, {i: -c for i, c in self.terms.items()}, self.degree)

    def __sub__(self, other: DifferentialForm) -> DifferentialForm:
        return self + (-other)

    def __mul__(self, factor: Any) -> DifferentialForm:
        if isinstance(factor, DifferentialForm):
            return self.wedge(factor)
        f = sympy.sympify(factor)
        return DifferentialForm(self.variables, {i: f * c for i, c in self.terms.items()}, self.degree)

    __rmul__ = __mul__

    def wedge(self, other: DifferentialForm) -> DifferentialForm:
        """Exterior product; the sign comes from sorting the concatenated indices."""
        self._check(other)
        out: dict[tuple[int, ...], Any] = {}
        for i1, c1 in self.terms.items():
            for i2, c2 in other.terms.items():
                sign, idx = sort_sign(i1 + i2)
                if sign:
                    out[idx] = out.get(idx, 0) + sign * c1 * c2
        return DifferentialForm(self.variables, out, self.degree + other.degree)

    def simplify(self) -> DifferentialForm:
        """Simplify every coefficient and drop those that vanish."""
        terms = {i: sympy.simplify(c) for i, c in self.terms.items()}
        return DifferentialForm(self.variables, terms, self.degree)

    def is_zero(self) -> bool:
        """Return ``True`` when every coefficient simplifies to zero."""
        return not self.simplify().terms

    def equals(self, other: DifferentialForm) -> bool:
        """Return ``True`` when the two forms agree after simplification."""
        if self.variables != other.variables:
            return False
        if self.degree != other.degree:
            return self.is_zero() and other.is_zero()
        return (self - other).is_zero()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DifferentialForm):
            return self.equals(other)
        if isinstance(other, (int, sympy.Expr)) and (other == 0 or self.degree == 0):
            return sympy.simplify(self.terms.get((), 0) - other) == 0 if self.degree == 0 else self.is_zero()
        return NotImplemented

    def coefficient(self, indices: Iterable[int]) -> Any:
        """Coefficient of ``dx_{i1} ^ ... ^ dx_{ip}`` for indices in any order."""
        sign, idx = sort_sign(tuple(indices))
        return sign * self.terms.get(idx, sympy.Integer(0))

    @property
    def is_top_form(self) -> bool:
        """``True`` when the degree equals the number of variables."""
        return self.degree == len(self.variables)

    def top_coefficient(self) -> Any:
        """Coefficient of ``dx_0 ^ ... ^ dx_{n-1}``."""
        if not self.is_top_form:
            raise ValidationError("not a form of top degree")
        return self.terms.get(tuple(range(len(self.variables))), sympy.Integer(0))

    def to_latex(self) -> str:
        """LaTeX source of the form."""
        if not self.terms:
            return "0"
        parts = []
        for idx, c in sorted(self.terms.items()):
            basis = " \\wedge ".join(f"d{sympy.latex(self.variables[i])}" for i in idx)
            parts.append(f"\\left({sympy.latex(c)}\\right)\\, {basis}" if basis else sympy.latex(c))
        return " + ".join(parts)

    def __repr__(self) -> str:
        if not self.terms:
            return f"DifferentialForm(0, degree={self.degree})"
        parts = []
        for idx, c in sorted(self.terms.items()):
            basis = "^".join(f"d{self.variables[i]}" for i in idx)
            parts.append(f"({c}) {basis}".strip())
        return "DifferentialForm(" + " + ".join(parts) + ")"


def zero(variables: Sequence[Any], degree: int) -> DifferentialForm:
    """The zero form of the given degree."""
    return DifferentialForm(variables, {}, degree)


def scalar(variables: Sequence[Any], expr: Any) -> DifferentialForm:
    """A function regarded as a 0-form."""
    return DifferentialForm(variables, {(): expr}, 0)


def d_var(variables: Sequence[Any], i: int) -> DifferentialForm:
    """The basis 1-form ``dx_i`` (``i`` is a 0-based position)."""
    return DifferentialForm(variables, {(i,): 1}, 1)
