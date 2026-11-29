r"""Integration-by-parts identities for one-loop bubbles and tadpoles.

With the measure normalised so that no factors of :math:`\pi` appear,

.. math::

   I(a_1, a_2) = (p^2)^{d/2 - a_1 - a_2}
      \frac{\Gamma(d/2 - a_1)\, \Gamma(d/2 - a_2)\, \Gamma(a_1 + a_2 - d/2)}
           {\Gamma(a_1)\, \Gamma(a_2)\, \Gamma(d - a_1 - a_2)}, \qquad
   T(a) = \frac{\Gamma(a - d/2)}{\Gamma(a)} (m^2)^{d/2 - a} .

The identities checked are

.. math::

   (d - 2 a_1 - a_2)\, I(a_1, a_2) - a_2 \left( I(a_1 - 1, a_2 + 1) - p^2 I(a_1, a_2 + 1) \right) = 0, \qquad
   (d - 2a)\, T(a) + 2 a m^2\, T(a + 1) = 0 .
"""

from __future__ import annotations

from typing import Any

import mpmath
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.integrals.polylog import working_digits

__all__ = [
    "T",
    "bubble",
    "bubble_ibp_residual",
    "ibp_report",
    "reduce_tadpole",
    "tadpole",
    "tadpole_ibp_residual",
]

T = sympy.Function("T")


def _mp(*values: Any) -> tuple[Any, ...]:
    return tuple(mpmath.mpmathify(v) for v in values)


def bubble(a1: Any, a2: Any, d: Any, p2: Any, digits: int | None = None) -> Any:
    """The massless bubble with propagator powers ``a1``, ``a2`` in ``d`` dimensions."""
    with mpmath.workdps(working_digits(digits)):
        x1, x2, dim, s = _mp(a1, a2, d, p2)
        gammas = mpmath.gamma(dim / 2 - x1) * mpmath.gamma(dim / 2 - x2) * mpmath.gamma(x1 + x2 - dim / 2)
        return (
            s ** (dim / 2 - x1 - x2)
            * gammas
            / (mpmath.gamma(x1) * mpmath.gamma(x2) * mpmath.gamma(dim - x1 - x2))
        )


def bubble_ibp_residual(a1: Any, a2: Any, d: Any, p2: Any, digits: int | None = None) -> Any:
    """Left-hand side of the bubble identity (zero up to rounding).

    References
    ----------
    [ChetyrkinTkachov1981]
    """
    with mpmath.workdps(working_digits(digits)):
        x1, x2, dim, s = _mp(a1, a2, d, p2)
        shifted = bubble(x1 - 1, x2 + 1, dim, s, digits) - s * bubble(x1, x2 + 1, dim, s, digits)
        return (dim - 2 * x1 - x2) * bubble(x1, x2, dim, s, digits) - x2 * shifted


def tadpole(a: Any, d: Any, m2: Any, digits: int | None = None) -> Any:
    """The massive tadpole with propagator power ``a`` in ``d`` dimensions."""
    with mpmath.workdps(working_digits(digits)):
        x, dim, mass = _mp(a, d, m2)
        return mpmath.gamma(x - dim / 2) / mpmath.gamma(x) * mass ** (dim / 2 - x)


def tadpole_ibp_residual(a: Any, d: Any, m2: Any, digits: int | None = None) -> Any:
    """Left-hand side of the tadpole identity (zero up to rounding)."""
    with mpmath.workdps(working_digits(digits)):
        x, dim, mass = _mp(a, d, m2)
        return (dim - 2 * x) * tadpole(x, dim, mass, digits) + 2 * x * mass * tadpole(
            x + 1, dim, mass, digits
        )


def reduce_tadpole(a: int, d: Any = None, m2: Any = None) -> Any:
    """Express ``T(a)`` through the master integral ``T(1)`` for a positive integer ``a``.

    Examples
    --------
    >>> import sympy
    >>> d, m2 = sympy.symbols("d m2")
    >>> reduce_tadpole(2, d, m2)
    -(d - 2)*T(1)/(2*m2)
    """
    if not isinstance(a, int) or a < 1:
        raise ValidationError("the reduction is implemented for positive integer powers")
    dim = sympy.Symbol("d") if d is None else sympy.sympify(d)
    mass = sympy.Symbol("m2") if m2 is None else sympy.sympify(m2)
    coefficient = sympy.Integer(1)
    for power in range(1, a):
        coefficient *= -(dim - 2 * power) / (2 * power * mass)
    return sympy.factor(coefficient) * T(1)


def ibp_report(digits: int | None = None) -> Result[dict[str, Any]]:
    """Residuals of both identities at non-integer sample parameters (numeric)."""
    used = working_digits(digits)
    bubbles = [("1.3", "0.7", "3.6", "2.5"), ("0.9", "1.4", "4.2", "0.8")]
    tadpoles = [("1.3", "3.7", "2.2"), ("2.6", "5.1", "0.4")]
    samples = {"bubble": bubbles, "tadpole": tadpoles}
    residuals = {
        "bubble": [abs(bubble_ibp_residual(a1, a2, d, p2, used)) for a1, a2, d, p2 in bubbles],
        "tadpole": [abs(tadpole_ibp_residual(a, d, m2, used)) for a, d, m2 in tadpoles],
    }
    report = {"samples": samples, "residuals": residuals, "digits": used}
    return Result(report, Provenance(Status.NUMERIC, "gamma functions in multi-precision arithmetic"))
