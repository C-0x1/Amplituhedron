"""Epistemic status labels and provenance records attached to results.

Every value the laboratory returns can state how it was obtained: by a published theorem, by an
exact computation, by a certified or plain numerical evaluation, by an experimental algorithm, or
as a conjecture.  Combined results inherit the weakest status of their inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Generic, TypeVar

__all__ = ["Provenance", "Result", "Status", "weakest"]

T = TypeVar("T")
U = TypeVar("U")


class Status(StrEnum):
    """How much confidence a result deserves, from strongest to weakest."""

    THEOREM = "theorem"
    EXACT = "exact"
    CERTIFIED = "certified"
    NUMERIC = "numeric"
    EXPERIMENTAL = "experimental"
    CONJECTURAL = "conjectural"
    AI_UNVERIFIED = "ai-unverified"

    @property
    def rank(self) -> int:
        """Ordering key: ``0`` for theorem-backed and exact results, larger for weaker ones."""
        return _RANK[self.value]


_RANK = {
    "theorem": 0,
    "exact": 0,
    "certified": 2,
    "numeric": 3,
    "experimental": 4,
    "conjectural": 5,
    "ai-unverified": 6,
}


def weakest(*statuses: Status) -> Status:
    """Return the weakest of the given statuses (the first one on ties).

    Examples
    --------
    >>> weakest(Status.EXACT, Status.NUMERIC)
    <Status.NUMERIC: 'numeric'>
    """
    if not statuses:
        raise ValueError("weakest() needs at least one status")
    result = statuses[0]
    for status in statuses[1:]:
        if status.rank > result.rank:
            result = status
    return result


def _merge(groups: tuple[tuple[str, ...], ...]) -> tuple[str, ...]:
    seen: list[str] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.append(item)
    return tuple(seen)


@dataclass(frozen=True)
class Provenance:
    """How a result was obtained.

    Parameters
    ----------
    status
        The epistemic status.
    method
        Short name of the algorithm or theorem used.
    assumptions
        Assumptions under which the result holds.
    references
        Keys of the reference database.
    details
        Optional free-form diagnostic data.
    """

    status: Status
    method: str
    assumptions: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    details: dict[str, Any] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", Status(self.status))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "references", tuple(self.references))

    def combine(self, *others: Provenance) -> Provenance:
        """Merge with other records: weakest status, union of assumptions and references."""
        everything = (self, *others)
        return Provenance(
            status=weakest(*(p.status for p in everything)),
            method=" + ".join(dict.fromkeys(p.method for p in everything)),
            assumptions=_merge(tuple(p.assumptions for p in everything)),
            references=_merge(tuple(p.references for p in everything)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary (the status as its string value)."""
        return {
            "status": self.status.value,
            "method": self.method,
            "assumptions": list(self.assumptions),
            "references": list(self.references),
            "details": self.details,
        }


@dataclass(frozen=True)
class Result(Generic[T]):
    """A value together with its provenance.

    Parameters
    ----------
    value
        The computed value.
    provenance
        How it was obtained.
    """

    value: T
    provenance: Provenance

    @property
    def status(self) -> Status:
        """Shortcut for ``provenance.status``."""
        return self.provenance.status

    def map(self, fn: Callable[[T], U]) -> Result[U]:
        """Apply ``fn`` to the value and keep the provenance."""
        return Result(fn(self.value), self.provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return ``{"value": ..., "provenance": ...}``."""
        return {"value": self.value, "provenance": self.provenance.to_dict()}
