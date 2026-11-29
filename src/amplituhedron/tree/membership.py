r"""Sign-flip membership tests for amplituhedra with :math:`m = 1, 2, 4`.

The tests use only brackets of :math:`Y` with the external data:

* :math:`m = 1`: the sequence :math:`\langle Y 1 \rangle, \dots, \langle Y n \rangle` has exactly
  :math:`k` sign changes;
* :math:`m = 2`: :math:`\langle Y\, i\, i{+}1 \rangle > 0` for :math:`i < n`,
  :math:`(-1)^{k-1} \langle Y\, n\, 1 \rangle > 0`, and
  :math:`\langle Y 1 2 \rangle, \dots, \langle Y 1 n \rangle` has exactly :math:`k` sign changes;
* :math:`m = 4`: :math:`\langle Y\, i\, i{+}1\, j\, j{+}1 \rangle > 0`,
  :math:`(-1)^{k-1} \langle Y\, i\, i{+}1\, n\, 1 \rangle > 0`, and
  :math:`\langle Y 1 2 3 4 \rangle, \dots, \langle Y 1 2 3 n \rangle` has exactly :math:`k` sign changes.

The strict conditions cut out an open set.  For :math:`m = 1` and :math:`m = 2` the amplituhedron is
described by the corresponding closed conditions (theorems); for :math:`m = 4` this description is
a conjecture.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.tree.brackets import bracket
from amplituhedron.tree.sign_variation import var, var_bar

__all__ = ["boundary_brackets", "flip_sequence", "in_closed_m1", "in_interior", "membership_report"]
__features__ = ("C2",)

_M4_ASSUMPTION = (
    "for m = 4 the images Y = C Z of totally positive C satisfy these conditions"
    " (Cauchy-Binet for the boundary brackets, sign flips as derived in the reference);"
    " that the conditions characterise the amplituhedron is the sign-flip conjecture"
)


def _check_m(m: int) -> None:
    if m not in (1, 2, 4):
        raise ValidationError(f"sign-flip tests are available for m = 1, 2, 4, got m = {m}")


def flip_sequence(Y: Any, Z: Any, m: int) -> list[Fraction]:
    """The sequence whose sign changes are counted: ``<Y i>``, ``<Y 1 i>`` or ``<Y 1 2 3 i>``."""
    _check_m(m)
    n = len(to_exact(Z))
    prefix = tuple(range(1, m))
    return [bracket(Y, Z, (*prefix, i)) for i in range(m, n + 1)]


def boundary_brackets(Y: Any, Z: Any, m: int) -> dict[Subset, Fraction]:
    r"""The brackets that are positive inside, keyed by their labels in cyclic order.

    Values of the wrapping brackets (labels ending in ``n, 1``) include the twist sign
    :math:`(-1)^{k-1}`.  For ``m = 1`` the dictionary is empty.
    """
    _check_m(m)
    A, B = to_exact(Y), to_exact(Z)
    k, n = len(A), len(B)
    twist = (-1) ** (k - 1)
    out: dict[Subset, Fraction] = {}
    if m == 2:
        for i in range(1, n):
            out[(i, i + 1)] = bracket(A, B, (i, i + 1))
        out[(n, 1)] = twist * bracket(A, B, (n, 1))
    elif m == 4:
        for i in range(1, n):
            for j in range(i + 2, n):
                out[(i, i + 1, j, j + 1)] = bracket(A, B, (i, i + 1, j, j + 1))
        for i in range(2, n - 1):
            out[(i, i + 1, n, 1)] = twist * bracket(A, B, (i, i + 1, n, 1))
    return out


def _orientation(values: list[Fraction]) -> int:
    return 1 if values and values[0] > 0 else -1


def in_interior(Y: Any, Z: Any, m: int) -> bool:
    """The open sign-flip test (see the module documentation).

    The overall orientation of ``Y`` is normalised first, so the answer depends only on the row
    space of ``Y``.

    References
    ----------
    [ArkaniHamedThomasTrnka2018], [KarpWilliams2019], [ParisiShermanBennettWilliams2023]

    Examples
    --------
    >>> Z = [[1, t, t**2, t**3] for t in range(5)]
    >>> in_interior([[-5, -20, -70, -254], [10, 30, 100, 354]], Z, 2)
    True
    """
    k = len(to_exact(Y))
    flips = flip_sequence(Y, Z, m)
    if m == 1:
        return var(flips) == k
    values = list(boundary_brackets(Y, Z, m).values())
    sign = _orientation(values)
    return all(sign * x > 0 for x in values) and var(flips) == k


def in_closed_m1(Y: Any, Z: Any) -> bool:
    r"""Membership in the closed :math:`m = 1` amplituhedron: :math:`\overline{\mathrm{var}} = k`.

    References
    ----------
    [KarpWilliams2019]
    """
    return var_bar(flip_sequence(Y, Z, 1)) == len(to_exact(Y))


def membership_report(Y: Any, Z: Any, m: int) -> Result[dict[str, Any]]:
    """The outcome of the open sign-flip test together with all the data it used and its status.

    The status is ``theorem`` for ``m = 1`` and ``m = 2`` and ``conjectural`` for ``m = 4``.
    """
    _check_m(m)
    k = len(to_exact(Y))
    flips = flip_sequence(Y, Z, m)
    edges = boundary_brackets(Y, Z, m)
    values = list(edges.values())
    sign = _orientation(values) if values else 1
    report = {
        "inside": in_interior(Y, Z, m),
        "k": k,
        "m": m,
        "orientation": sign,
        "boundary_brackets": edges,
        "nonpositive_boundary_brackets": [key for key, v in edges.items() if sign * v <= 0],
        "flip_sequence": flips,
        "var": var(flips),
        "var_bar": var_bar(flips),
        "required_flips": k,
    }
    if m == 1:
        provenance = Provenance(Status.THEOREM, "sign variation of <Y i>", references=("KarpWilliams2019",))
    elif m == 2:
        provenance = Provenance(
            Status.THEOREM,
            "sign-flip conditions for m = 2",
            references=("ArkaniHamedThomasTrnka2018", "ParisiShermanBennettWilliams2023"),
        )
    else:
        provenance = Provenance(
            Status.CONJECTURAL,
            "sign-flip conditions for m = 4",
            assumptions=(_M4_ASSUMPTION,),
            references=("ArkaniHamedThomasTrnka2018",),
        )
    return Result(report, provenance)
