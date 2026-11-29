r"""Goncharov polylogarithms and harmonic polylogarithms by numerical iterated integration.

.. math:: G(a_1, \dots, a_n; x) = \int_0^x \frac{dt}{t - a_1}\, G(a_2, \dots, a_n; t), \qquad G(; x) = 1,

with :math:`G(0, \dots, 0; x) = \log^n(x) / n!`.  The nested quadrature costs time exponential in the
weight and is meant for cross-checks at low weight.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mpmath

from amplituhedron.core.errors import ValidationError
from amplituhedron.integrals.polylog import working_digits

__all__ = ["goncharov_G", "hpl"]


def _g(weights: tuple[Any, ...], x: Any) -> Any:
    if not weights:
        return mpmath.mpf(1)
    if all(a == 0 for a in weights):
        return mpmath.log(x) ** len(weights) / mpmath.factorial(len(weights))
    head, rest = weights[0], weights[1:]
    return mpmath.quad(lambda t: _g(rest, t) / (t - head), [0, x])


def goncharov_G(weights: Sequence[Any], x: Any, digits: int | None = None) -> Any:
    r"""The Goncharov polylogarithm :math:`G(a_1, \dots, a_n; x)` for real :math:`x > 0`.

    Supported: weights without trailing zeros (or all zero), none of them on the integration
    path :math:`(0, x]`.

    References
    ----------
    [GoncharovEtAl2010]

    Examples
    --------
    >>> mpmath.nstr(goncharov_G((0, 1), "0.4", 20), 12)
    '-0.449282974471'
    """
    with mpmath.workdps(working_digits(digits)):
        point = mpmath.mpmathify(x)
        ws = tuple(mpmath.mpmathify(a) for a in weights)
        if not point > 0:
            raise ValidationError("the argument must be a positive real number")
        if ws and ws[-1] == 0 and any(a != 0 for a in ws):
            raise ValidationError(
                "weights with trailing zeros need shuffle regularisation, which is not provided"
            )
        if any(mpmath.im(a) == 0 and 0 < mpmath.re(a) <= point for a in ws):
            raise ValidationError("a weight lies on the integration path (0, x]")
        return _g(ws, point)


def hpl(word: Sequence[int], x: Any, digits: int | None = None) -> Any:
    r"""The harmonic polylogarithm :math:`H(w; x)` for a word in :math:`\{0, 1, -1\}` and :math:`0 < x < 1`.

    :math:`H(w; x) = (-1)^p G(w; x)` with :math:`p` the number of entries equal to :math:`+1`.
    """
    letters = tuple(word)
    if any(a not in (0, 1, -1) for a in letters):
        raise ValidationError("the letters of a harmonic polylogarithm are 0, 1 and -1")
    sign = (-1) ** sum(1 for a in letters if a == 1)
    return sign * goncharov_G(letters, x, digits)
