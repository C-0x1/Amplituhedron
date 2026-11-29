r"""Classical polylogarithms and their functional equations in multi-precision arithmetic.

All functions evaluate with ``mpmath`` at the number of digits given by ``digits`` or, by default,
by the package configuration.  The ``*_residual`` functions return the left-hand side minus the
right-hand side of an identity; they vanish up to rounding.
"""

from __future__ import annotations

from typing import Any

import mpmath

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError

__all__ = [
    "bloch_wigner",
    "five_term_residual",
    "inversion_residual",
    "li",
    "reflection_residual",
    "rogers_L",
    "working_digits",
]


def working_digits(digits: int | None = None) -> int:
    """The number of decimal digits to work with (the configured default when ``None``)."""
    return int(get_config().precision_digits if digits is None else digits)


def li(n: int, x: Any, digits: int | None = None) -> Any:
    r"""The polylogarithm :math:`\mathrm{Li}_n(x)`.

    Examples
    --------
    >>> mpmath.nstr(li(2, 1, 30), 20)
    '1.6449340668482264365'
    """
    with mpmath.workdps(working_digits(digits)):
        return mpmath.polylog(n, mpmath.mpmathify(x))


def rogers_L(x: Any, digits: int | None = None) -> Any:
    r"""The Rogers dilogarithm for :math:`0 < x < 1`.

    :math:`L(x) = \mathrm{Li}_2(x) + \tfrac12 \log x \log(1 - x)`.
    """
    with mpmath.workdps(working_digits(digits)):
        z = mpmath.mpmathify(x)
        if not 0 < z < 1:
            raise ValidationError("the Rogers dilogarithm is implemented for 0 < x < 1")
        return mpmath.polylog(2, z) + mpmath.log(z) * mpmath.log(1 - z) / 2


def five_term_residual(x: Any, y: Any, digits: int | None = None) -> Any:
    r"""Residual of the five-term relation for :math:`0 < x, y < 1`.

    .. math::

       L(x) + L(y) - L(xy) - L\!\left(\frac{x (1 - y)}{1 - xy}\right)
       - L\!\left(\frac{y (1 - x)}{1 - xy}\right) = 0 .
    """
    with mpmath.workdps(working_digits(digits)):
        a, b = mpmath.mpmathify(x), mpmath.mpmathify(y)
        terms = (a * b, a * (1 - b) / (1 - a * b), b * (1 - a) / (1 - a * b))
        return rogers_L(a, digits) + rogers_L(b, digits) - sum(rogers_L(t, digits) for t in terms)


def inversion_residual(x: Any, digits: int | None = None) -> Any:
    r"""Residual of the inversion relation for :math:`x < 0`.

    :math:`\mathrm{Li}_2(x) + \mathrm{Li}_2(1/x) + \pi^2/6 + \tfrac12 \log^2(-x) = 0`.
    """
    with mpmath.workdps(working_digits(digits)):
        z = mpmath.mpmathify(x)
        if not z < 0:
            raise ValidationError("the inversion relation is stated for x < 0")
        return mpmath.polylog(2, z) + mpmath.polylog(2, 1 / z) + mpmath.pi**2 / 6 + mpmath.log(-z) ** 2 / 2


def reflection_residual(x: Any, digits: int | None = None) -> Any:
    r"""Residual of the reflection relation for :math:`0 < x < 1`.

    :math:`\mathrm{Li}_2(x) + \mathrm{Li}_2(1 - x) - \pi^2/6 + \log x \log(1 - x) = 0`.
    """
    with mpmath.workdps(working_digits(digits)):
        z = mpmath.mpmathify(x)
        if not 0 < z < 1:
            raise ValidationError("the reflection relation is stated for 0 < x < 1")
        total = mpmath.polylog(2, z) + mpmath.polylog(2, 1 - z) - mpmath.pi**2 / 6
        return total + mpmath.log(z) * mpmath.log(1 - z)


def bloch_wigner(z: Any, digits: int | None = None) -> Any:
    r"""The Bloch–Wigner function :math:`D(z) = \operatorname{Im} \mathrm{Li}_2(z) + \arg(1 - z) \log |z|`.

    It is real-analytic away from 0 and 1, vanishes on the real axis and satisfies the five-term
    relation without logarithmic corrections.
    """
    with mpmath.workdps(working_digits(digits)):
        w = mpmath.mpmathify(z)
        if w in (0, 1):
            return mpmath.mpf(0)
        return mpmath.im(mpmath.polylog(2, w)) + mpmath.arg(1 - w) * mpmath.log(abs(w))
