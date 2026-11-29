"""Summaries returned by the :class:`~amplituhedron.sdk.lab.Lab` facade.

Every summary is a frozen dataclass that carries the :class:`~amplituhedron.core.status.Provenance`
of the computation it reports, so its status travels with the number. ``to_dict`` returns plain
JSON-compatible data (exact fractions are encoded by :func:`~amplituhedron.core.serialization.to_jsonable`),
and ``_repr_markdown_`` renders a table whose status line is shown in bold.

Examples
--------
>>> from fractions import Fraction
>>> from amplituhedron.core.status import Provenance, Status
>>> summary = FormValue("omega_k1", Fraction(13, 18000), "A(n=5,k=1,m=2)",
...                     Provenance(Status.THEOREM, "fan of simplex functions"))
>>> summary.to_dict()["value"]
{'$frac': '13/18000'}
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from amplituhedron.core.serialization import to_jsonable
from amplituhedron.core.status import Provenance

__all__ = [
    "AmplitudeValue",
    "CellSummary",
    "FormValue",
    "MembershipSummary",
    "PositivitySummary",
]


def _text(value: object) -> str:
    """Render one table cell: tuples as parentheses, lists as brackets, pipes escaped."""
    if isinstance(value, tuple):
        return "(" + ", ".join(_text(item) for item in value) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_text(item) for item in value) + "]"
    return str(value).replace("|", "\\|")


def _status_line(provenance: Provenance) -> str:
    """The bold status line that closes every rendered summary."""
    refs = f" ({', '.join(provenance.references)})" if provenance.references else ""
    return f"**Status: {provenance.status.value}.** Method: {provenance.method}{refs}."


def _markdown(title: str, rows: Sequence[tuple[str, object]], provenance: Provenance) -> str:
    """A titled two-column table followed by the status line."""
    body = [f"| {name} | {_text(value)} |" for name, value in rows]
    lines = [f"### {title}", "", "| field | value |", "| --- | --- |", *body, "", _status_line(provenance)]
    return "\n".join(lines)


def _encode(payload: dict[str, Any], provenance: Provenance) -> dict[str, Any]:
    """Attach the provenance to a payload and make the whole mapping JSON-compatible."""
    return to_jsonable({**payload, "provenance": provenance.to_dict()})


@dataclass(frozen=True)
class PositivitySummary:
    r"""Sign data of the maximal minors of a point :math:`C \in \mathrm{Gr}(k,n)`.

    Parameters
    ----------
    classification
        One of ``totally-positive``, ``totally-nonnegative`` or ``not-positive``.
    shape
        The pair ``(k, n)`` of the matrix.
    num_minors
        The number of maximal minors, :math:`\binom{n}{k}`.
    num_zero
        The number of vanishing maximal minors.
    smallest_nonzero_minor
        The smallest absolute value of a nonzero maximal minor, or ``None`` if all vanish.
    violations
        The index sets whose minors have the wrong sign for the classification.
    provenance
        The provenance of the exact minor computation.
    """

    classification: str
    shape: tuple[int, int]
    num_minors: int
    num_zero: int
    smallest_nonzero_minor: Fraction | None
    violations: tuple[tuple[int, ...], ...]
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible data encoded by ``to_jsonable``, with the provenance under ``"provenance"``."""
        return _encode(
            {
                "classification": self.classification,
                "shape": self.shape,
                "num_minors": self.num_minors,
                "num_zero": self.num_zero,
                "smallest_nonzero_minor": self.smallest_nonzero_minor,
                "violations": self.violations,
            },
            self.provenance,
        )

    def _repr_markdown_(self) -> str:
        """Markdown table for notebooks."""
        rows: list[tuple[str, object]] = [
            ("classification", self.classification),
            ("Gr(k, n)", f"Gr({self.shape[0]}, {self.shape[1]})"),
            ("maximal minors", self.num_minors),
            ("vanishing minors", self.num_zero),
            ("smallest nonzero minor", self.smallest_nonzero_minor),
            ("wrong-sign index sets", len(self.violations)),
        ]
        return _markdown("Positivity", rows, self.provenance)


@dataclass(frozen=True)
class CellSummary:
    """Combinatorial data of one positroid cell.

    Parameters
    ----------
    one_line
        The affine permutation in one-line notation.
    k
        The rank of the cell.
    n
        The number of columns.
    dimension
        The dimension of the cell.
    length
        The length of the affine permutation.
    loops
        The loop labels, i.e. the columns that are zero.
    coloops
        The coloop labels, i.e. the columns that are full.
    provenance
        The provenance of the combinatorial computation.
    """

    one_line: tuple[int, ...]
    k: int
    n: int
    dimension: int
    length: int
    loops: tuple[int, ...]
    coloops: tuple[int, ...]
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible data encoded by ``to_jsonable``, with the provenance under ``"provenance"``."""
        return _encode(
            {
                "one_line": self.one_line,
                "k": self.k,
                "n": self.n,
                "dimension": self.dimension,
                "length": self.length,
                "loops": self.loops,
                "coloops": self.coloops,
            },
            self.provenance,
        )

    def _repr_markdown_(self) -> str:
        """Markdown table for notebooks."""
        rows: list[tuple[str, object]] = [
            ("one-line notation", self.one_line),
            ("Gr(k, n)", f"Gr({self.k}, {self.n})"),
            ("dimension", self.dimension),
            ("length", self.length),
            ("loops", self.loops),
            ("coloops", self.coloops),
        ]
        return _markdown("Positroid cell", rows, self.provenance)


@dataclass(frozen=True)
class MembershipSummary:
    """The result of the open sign-flip test for :math:`Y \\in \\mathcal{A}_{n,k,m}`.

    Parameters
    ----------
    inside
        ``True`` if the sign-flip test places :math:`Y` in the interior.
    k
        The number of rows of :math:`Y`.
    m
        The parameter :math:`m` of the amplituhedron.
    orientation
        The sign of the oriented boundary brackets.
    flip_count
        The number of sign flips found.
    var
        The sign variation of the flip sequence.
    required_flips
        The number of flips the interior requires, namely :math:`k`.
    nonpositive_brackets
        The index sets of boundary brackets with the wrong orientation.
    provenance
        The provenance of the test, which depends on :math:`m`.
    """

    inside: bool
    k: int
    m: int
    orientation: int
    flip_count: int
    var: int
    required_flips: int
    nonpositive_brackets: tuple[tuple[int, ...], ...]
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible data encoded by ``to_jsonable``, with the provenance under ``"provenance"``."""
        return _encode(
            {
                "inside": self.inside,
                "k": self.k,
                "m": self.m,
                "orientation": self.orientation,
                "flip_count": self.flip_count,
                "var": self.var,
                "required_flips": self.required_flips,
                "nonpositive_brackets": self.nonpositive_brackets,
            },
            self.provenance,
        )

    def _repr_markdown_(self) -> str:
        """Markdown table for notebooks."""
        rows: list[tuple[str, object]] = [
            ("inside the amplituhedron", "yes" if self.inside else "no"),
            ("k", self.k),
            ("m", self.m),
            ("sign flips found", f"{self.flip_count} of {self.required_flips} required"),
            ("sign variation", self.var),
            ("wrong-orientation brackets", len(self.nonpositive_brackets)),
        ]
        return _markdown("Membership", rows, self.provenance)


@dataclass(frozen=True)
class FormValue:
    """The value of a canonical function at one point.

    Parameters
    ----------
    form
        The name of the function that was evaluated, for example ``"omega_k1"``.
    value
        The exact value.
    label
        The label of the parameters, for example ``"A(n=5,k=1,m=2)"``.
    provenance
        The provenance of the form, which records its hypotheses and references.
    """

    form: str
    value: Fraction
    label: str
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible data encoded by ``to_jsonable``, with the provenance under ``"provenance"``."""
        return _encode({"form": self.form, "value": self.value, "label": self.label}, self.provenance)

    def _repr_markdown_(self) -> str:
        """Markdown table for notebooks."""
        rows: list[tuple[str, object]] = [
            ("form", self.form),
            ("parameters", self.label),
            ("value", self.value),
        ]
        return _markdown("Canonical function", rows, self.provenance)


@dataclass(frozen=True)
class AmplitudeValue:
    """An exact scattering amplitude for one helicity configuration.

    Parameters
    ----------
    helicities
        The helicities :math:`\\pm 1` of the external gluons, in colour order.
    value
        The exact value in the normalisation of the Berends-Giele recursion.
    provenance
        The provenance of the recursion.
    """

    helicities: tuple[int, ...]
    value: Fraction
    provenance: Provenance

    @property
    def n(self) -> int:
        """The number of external particles."""
        return len(self.helicities)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible data encoded by ``to_jsonable``, with the provenance under ``"provenance"``."""
        return _encode({"helicities": self.helicities, "n": self.n, "value": self.value}, self.provenance)

    def _repr_markdown_(self) -> str:
        """Markdown table for notebooks."""
        rows: list[tuple[str, object]] = [
            ("helicities", self.helicities),
            ("points", self.n),
            ("value", self.value),
        ]
        return _markdown("Amplitude", rows, self.provenance)
