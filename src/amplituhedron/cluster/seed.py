r"""Seeds of cluster algebras: a quiver with a variable at each vertex.

Mutation at :math:`v` replaces :math:`x_v` by

.. math:: x_v' = \frac{\prod_{b_{uv} > 0} x_u^{b_{uv}} + \prod_{b_{uv} < 0} x_u^{-b_{uv}}}{x_v}

and mutates the quiver.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy

from amplituhedron.cluster.quiver import Quiver
from amplituhedron.core.errors import ValidationError

__all__ = ["Seed", "symbolic_seed"]


class Seed:
    """A quiver together with one variable per vertex (exact numbers or sympy expressions).

    References
    ----------
    [FominZelevinsky2002]

    Examples
    --------
    >>> seed = symbolic_seed(Quiver([[0, 1], [-1, 0]]))
    >>> seed.mutate(1).variables[0]
    (x2 + 1)/x1
    """

    def __init__(self, quiver: Quiver, variables: Sequence[Any]) -> None:
        if len(variables) != quiver.size:
            raise ValidationError("a seed needs exactly one variable per vertex")
        self.quiver = quiver
        self.variables: tuple[Any, ...] = tuple(variables)

    def exchange_polynomial(self, v: Any) -> Any:
        """The sum of the two monomials in the exchange relation at ``v``."""
        k = self.quiver.index(v)
        one: Any = (
            Fraction(1) if all(isinstance(x, (int, Fraction)) for x in self.variables) else sympy.Integer(1)
        )
        incoming, outgoing = one, one
        for u in range(self.quiver.size):
            b = self.quiver.B[u][k]
            if b > 0:
                incoming = incoming * self.variables[u] ** b
            elif b < 0:
                outgoing = outgoing * self.variables[u] ** (-b)
        return incoming + outgoing

    def mutate(self, v: Any) -> Seed:
        """The seed obtained by mutation at the mutable vertex ``v``."""
        k = self.quiver.index(v)
        new_quiver = self.quiver.mutate(v)
        value = self.exchange_polynomial(v) / self.variables[k]
        if isinstance(value, sympy.Expr):
            value = sympy.cancel(value)
        variables = list(self.variables)
        variables[k] = value
        return Seed(new_quiver, variables)

    def cluster(self) -> tuple[Any, ...]:
        """The variables at the mutable vertices."""
        return tuple(x for x, f in zip(self.variables, self.quiver.frozen) if not f)

    def x_coordinates(self) -> dict[Any, Any]:
        r"""The coordinates :math:`X_v = \prod_u x_u^{b_{uv}}` at the mutable vertices."""
        out = {}
        for k, name in enumerate(self.quiver.names):
            if self.quiver.frozen[k]:
                continue
            value: Any = 1
            for u in range(self.quiver.size):
                value = value * self.variables[u] ** self.quiver.B[u][k]
            out[name] = value
        return out

    def laurent_check(self, v: Any) -> bool:
        """Check that mutation at ``v`` creates a Laurent polynomial with positive coefficients.

        The variables of the seed must be sympy expressions in the symbols of an initial cluster.
        """
        new = self.mutate(v).variables[self.quiver.index(v)]
        numerator, denominator = sympy.fraction(sympy.cancel(sympy.together(new)))
        symbols = sorted(new.free_symbols, key=str)
        if not symbols:
            return bool(new > 0)
        monomial = len(sympy.Poly(denominator, *symbols).terms()) == 1
        return monomial and all(c > 0 for c in sympy.Poly(numerator, *symbols).coeffs())


def symbolic_seed(quiver: Quiver) -> Seed:
    """The seed with the symbols ``x1, x2, ...`` at the vertices."""
    return Seed(quiver, sympy.symbols(f"x1:{quiver.size + 1}"))
