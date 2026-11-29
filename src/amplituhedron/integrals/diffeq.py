r"""Differential equations in canonical (epsilon) form.

A system is :math:`d f = \epsilon \sum_i A_i\, d\log(l_i)\, f` with constant matrices :math:`A_i` and an
alphabet of letters :math:`l_i`.  It can be solved order by order in :math:`\epsilon` in terms of
iterated integrals, and numerically at fixed :math:`\epsilon`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy

from amplituhedron.core.errors import ValidationError

__all__ = [
    "EpsilonSystem",
    "integrability_check",
    "known_box_solution",
    "massless_box_system",
    "residual_order_by_order",
    "solve_numerically",
]

EPS = sympy.Symbol("epsilon")


@dataclass(frozen=True)
class EpsilonSystem:
    """A canonical system of differential equations.

    Parameters
    ----------
    letters
        The letters of the alphabet, sympy expressions in the variables.
    matrices
        One constant square matrix per letter.
    variables
        The kinematic variables (default: the free symbols of the letters, sorted by name).
    """

    letters: tuple[Any, ...]
    matrices: tuple[Any, ...]
    variables: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        letters = tuple(sympy.sympify(letter) for letter in self.letters)
        matrices = tuple(sympy.Matrix(m) for m in self.matrices)
        if len(letters) != len(matrices) or not letters:
            raise ValidationError("a system needs one matrix per letter")
        if len({m.shape for m in matrices}) != 1 or matrices[0].rows != matrices[0].cols:
            raise ValidationError("all matrices must be square and of the same size")
        variables = tuple(self.variables) or tuple(
            sorted({v for l in letters for v in l.free_symbols}, key=str)
        )
        object.__setattr__(self, "letters", letters)
        object.__setattr__(self, "matrices", matrices)
        object.__setattr__(self, "variables", variables)

    @property
    def size(self) -> int:
        """Number of functions."""
        return int(self.matrices[0].rows)

    def connection(self, variable: Any) -> Any:
        r"""The matrix :math:`\sum_i A_i\, \partial \log(l_i) / \partial v` for one variable."""
        total = sympy.zeros(self.size, self.size)
        for letter, matrix in zip(self.letters, self.matrices):
            total += matrix * (sympy.diff(letter, variable) / letter)
        return total


def massless_box_system() -> EpsilonSystem:
    """The canonical system of the massless one-loop box family in ``x = t / s``.

    References
    ----------
    [Henn2013]
    """
    x = sympy.Symbol("x", positive=True)
    a_x = [[-1, 0, 0], [0, 0, 0], [-2, 0, -1]]
    a_1x = [[0, 0, 0], [0, 0, 0], [2, 2, 1]]
    return EpsilonSystem((x, 1 + x), (a_x, a_1x), (x,))


def known_box_solution(order: int = 2) -> list[Any]:
    r"""A solution of :func:`massless_box_system` through order :math:`\epsilon^2`.

    :math:`f_1 = -x^{-\epsilon}`, :math:`f_2 = -1`,
    :math:`f_3 = 4 - 2 \epsilon \log x - \pi^2 \epsilon^2 + O(\epsilon^3)`.
    """
    if not 0 <= order <= 2:
        raise ValidationError("the stored solution is available through order 2")
    x = sympy.Symbol("x", positive=True)
    f1 = sympy.series(-(x ** (-EPS)), EPS, 0, order + 1).removeO()
    f3 = sum(c * EPS**k for k, c in enumerate((4, -2 * sympy.log(x), -(sympy.pi**2))[: order + 1]))
    return [sympy.expand(f1), sympy.Integer(-1), f3]


def residual_order_by_order(system: EpsilonSystem, solution: Sequence[Any], order: int) -> list[list[Any]]:
    r"""Coefficients of the powers of :math:`\epsilon` in :math:`\partial_x f - \epsilon A f`.

    The result has one row per order and one entry per function; a solution through the given
    order gives zeros.  The system must have a single variable.
    """
    if len(system.variables) != 1 or len(solution) != system.size:
        raise ValidationError("this check needs a one-variable system and one function per row")
    x = system.variables[0]
    f = sympy.Matrix([sympy.sympify(s) for s in solution])
    residual = f.diff(x) - EPS * system.connection(x) * f
    rows = []
    for k in range(order + 1):
        row = []
        for entry in residual:
            expanded = sympy.series(sympy.expand(entry), EPS, 0, order + 1).removeO()
            row.append(sympy.simplify(sympy.expand(expanded).coeff(EPS, k)))
        rows.append(row)
    return rows


def solve_numerically(
    system: EpsilonSystem, f0: Sequence[float], x0: float, x1: float, eps: float, rtol: float = 1e-10
) -> np.ndarray:
    """Integrate a one-variable system from ``x0`` to ``x1`` at a fixed value of epsilon (numeric)."""
    from scipy.integrate import solve_ivp

    if len(system.variables) != 1:
        raise ValidationError("numerical integration is implemented for one variable")
    x = system.variables[0]
    connection = sympy.lambdify(x, system.connection(x), "numpy")

    def rhs(t: float, f: np.ndarray) -> np.ndarray:
        return np.asarray(eps * np.array(connection(t), dtype=float) @ f)

    solution = solve_ivp(rhs, (x0, x1), np.asarray(f0, dtype=float), rtol=rtol, atol=1e-12)
    if not solution.success:
        raise ValidationError(f"the integration failed: {solution.message}")
    return np.asarray(solution.y[:, -1])


def integrability_check(system: EpsilonSystem) -> bool:
    r"""Check :math:`\Omega \wedge \Omega = 0` for :math:`\Omega = \sum_i A_i\, d\log l_i`.

    For a single variable the condition is empty.  For several variables the commutators
    :math:`[A_i, A_j]` weighted by :math:`d\log l_i \wedge d\log l_j` must cancel.
    """
    variables = system.variables
    for p in range(len(variables)):
        for q in range(p + 1, len(variables)):
            omega_p, omega_q = system.connection(variables[p]), system.connection(variables[q])
            commutator = (omega_p * omega_q - omega_q * omega_p).applyfunc(
                lambda e: sympy.cancel(sympy.together(e))
            )
            if commutator != sympy.zeros(system.size, system.size):
                return False
    return True
