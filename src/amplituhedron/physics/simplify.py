r"""Symbolic spinor expressions and their comparison on momentum-conserving kinematics.

Expressions are built from the sympy functions ``A(i, j)`` for :math:`\langle i j \rangle`,
``B(i, j)`` for :math:`[i j]` and ``S(i, j, ...)`` for the invariant of a set of particles.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.physics.kinematics import Kinematics, random_kinematics

__all__ = [
    "A",
    "B",
    "S",
    "apply_schouten",
    "canonicalize_brackets",
    "equivalent_on_shell",
    "evaluate_on",
    "numeric_fingerprint",
    "to_latex",
]
__features__ = ("R31",)

A = sympy.Function("A")
B = sympy.Function("B")
S = sympy.Function("S")


def canonicalize_brackets(expr: Any) -> Any:
    """Sort the arguments of every bracket, using antisymmetry of ``A``, ``B`` and symmetry of ``S``.

    Examples
    --------
    >>> canonicalize_brackets(A(2, 1) * B(3, 1) + S(2, 1))
    A(1, 2)*B(1, 3) + S(1, 2)
    """
    e = sympy.sympify(expr)

    def antisymmetric(f: Any) -> Any:
        def rule(i: Any, j: Any) -> Any:
            if i == j:
                return sympy.Integer(0)
            return f(i, j) if sympy.default_sort_key(i) < sympy.default_sort_key(j) else -f(j, i)

        return rule

    e = e.replace(A, antisymmetric(A)).replace(B, antisymmetric(B))
    return e.replace(S, lambda *args: S(*sorted(args, key=sympy.default_sort_key)))


def evaluate_on(expr: Any, kin: Kinematics) -> Fraction:
    """Exact value of an expression at the given kinematics."""
    e = sympy.sympify(expr)
    e = e.replace(A, lambda i, j: _rational(kin.angle(int(i), int(j))))
    e = e.replace(B, lambda i, j: _rational(kin.square(int(i), int(j))))
    e = e.replace(S, lambda *args: _rational(kin.mandelstam(*(int(a) for a in args))))
    value = e if e.is_Rational else sympy.nsimplify(e)  # nsimplify can rewrite a large rational as a product
    if not value.is_Rational:
        raise ValidationError(f"the expression did not evaluate to a rational number: {value}")
    return Fraction(int(value.p), int(value.q))


def _rational(x: Fraction) -> Any:
    return sympy.Rational(x.numerator, x.denominator)


def numeric_fingerprint(expr: Any, n: int, seeds: Iterable[int] = (0, 1, 2)) -> list[Fraction]:
    """Exact values of an expression on seeded random ``n``-point kinematics."""
    return [evaluate_on(expr, random_kinematics(n, seed)) for seed in seeds]


def equivalent_on_shell(e1: Any, e2: Any, n: int, trials: int = 4) -> Result[bool]:
    """Compare two expressions on momentum-conserving ``n``-point kinematics.

    The values are exact.  A single point where they differ proves inequality (status
    ``exact``); agreement at ``trials`` random points is evidence of equality (status
    ``numeric``).
    """
    difference = sympy.sympify(e1) - sympy.sympify(e2)
    for seed in range(trials):
        if evaluate_on(difference, random_kinematics(n, seed)) != 0:
            note = (f"the expressions differ on the kinematics with seed {seed}",)
            return Result(False, Provenance(Status.EXACT, "exact evaluation at a point", note))
    note = (f"agreement on {trials} random kinematic point(s)",)
    return Result(True, Provenance(Status.NUMERIC, "exact evaluation at random kinematics", note))


def apply_schouten(expr: Any, i: int, j: int, k: int, l: int) -> Any:
    r"""Rewrite products with the Schouten identity.

    Every product :math:`\langle ij \rangle \langle kl \rangle` in the expanded expression is
    replaced by :math:`-\langle ik \rangle \langle lj \rangle - \langle il \rangle \langle jk \rangle`.
    """
    product = canonicalize_brackets(A(i, j) * A(k, l))
    replacement = canonicalize_brackets(-A(i, k) * A(l, j) - A(i, l) * A(j, k))
    if product.could_extract_minus_sign():
        product, replacement = -product, -replacement
    return sympy.expand(sympy.expand(canonicalize_brackets(expr)).subs(product, replacement))


def to_latex(expr: Any) -> str:
    r"""LaTeX with :math:`\langle i j \rangle`, :math:`[i j]` and :math:`s_{ij}` for the bracket functions."""
    e = canonicalize_brackets(expr)

    def labels(args: tuple[Any, ...], joiner: str) -> str:
        return joiner.join(str(a) for a in args)

    e = e.replace(A, lambda *args: sympy.Symbol("\\langle " + labels(args, " ") + " \\rangle"))
    e = e.replace(B, lambda *args: sympy.Symbol("[" + labels(args, " ") + "]"))
    e = e.replace(S, lambda *args: sympy.Symbol("s_{" + labels(args, "") + "}"))
    return str(sympy.latex(e))
