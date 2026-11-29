r"""The one-loop box function of Usyukina and Davydychev.

.. math::

   \Phi(x, y) = \frac{1}{\lambda} \left[ 2 \left( \mathrm{Li}_2(-\rho x) + \mathrm{Li}_2(-\rho y) \right)
      + \log(\rho x) \log(\rho y) + \log\frac{y}{x} \log\frac{1 + \rho y}{1 + \rho x}
      + \frac{\pi^2}{3} \right],

with :math:`\lambda = \sqrt{(1 - x - y)^2 - 4 x y}` and :math:`\rho = 2 / (1 - x - y + \lambda)`.  It also
has the one-parameter representation

.. math:: \Phi(x, y) = - \int_0^1 \frac{\log(y / x) + 2 \log t}{y t^2 + (1 - x - y) t + x}\, dt .

In dual-conformal cross-ratios :math:`(u, v)` the same function is the four-mass box.
"""

from __future__ import annotations

from typing import Any

import mpmath

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.integrals.polylog import working_digits

__all__ = ["compare_box", "four_mass_box", "phi_closed", "phi_integral"]


def _arguments(x: Any, y: Any) -> tuple[Any, Any]:
    a, b = mpmath.mpmathify(x), mpmath.mpmathify(y)
    if not (a > 0 and b > 0):
        raise ValidationError("the box function is implemented for positive arguments")
    return a, b


def phi_closed(x: Any, y: Any, digits: int | None = None) -> Any:
    r"""The closed form of :math:`\Phi(x, y)` for :math:`x, y > 0` with :math:`\lambda^2 > 0`.

    References
    ----------
    [UsyukinaDavydychev1993]

    Examples
    --------
    >>> mpmath.nstr(phi_closed("0.1", "0.2", 25), 15)
    '7.54222913781127'
    """
    with mpmath.workdps(working_digits(digits)):
        a, b = _arguments(x, y)
        discriminant = (1 - a - b) ** 2 - 4 * a * b
        if not discriminant > 0:
            raise ValidationError("the closed form is implemented for (1 - x - y)^2 > 4 x y")
        lam = mpmath.sqrt(discriminant)
        rho = 2 / (1 - a - b + lam)
        total = 2 * (mpmath.polylog(2, -rho * a) + mpmath.polylog(2, -rho * b))
        total += mpmath.log(rho * a) * mpmath.log(rho * b)
        total += mpmath.log(b / a) * mpmath.log((1 + rho * b) / (1 + rho * a)) + mpmath.pi**2 / 3
        return mpmath.re(total / lam)


def phi_integral(x: Any, y: Any, digits: int | None = None) -> Any:
    r"""The one-parameter integral representation of :math:`\Phi(x, y)` by numerical quadrature."""
    with mpmath.workdps(working_digits(digits)):
        a, b = _arguments(x, y)

        def integrand(t: Any) -> Any:
            return (mpmath.log(b / a) + 2 * mpmath.log(t)) / (b * t**2 + (1 - a - b) * t + a)

        return -mpmath.quad(integrand, [0, mpmath.mpf(1) / 2, 1])


def four_mass_box(u: Any, v: Any, digits: int | None = None) -> Any:
    """The dual-conformal four-mass box as a function of its two cross-ratios."""
    return phi_closed(u, v, digits)


def compare_box(x: Any, y: Any, digits: int | None = None) -> Result[dict[str, Any]]:
    """Evaluate both representations and report their difference (numeric)."""
    closed, integral = phi_closed(x, y, digits), phi_integral(x, y, digits)
    with mpmath.workdps(working_digits(digits)):
        difference = abs(closed - integral)
    report = {
        "closed": closed,
        "integral": integral,
        "difference": difference,
        "digits": working_digits(digits),
    }
    provenance = Provenance(
        Status.NUMERIC,
        "closed form against numerical quadrature",
        references=("UsyukinaDavydychev1993",),
    )
    return Result(report, provenance)
