"""Conjectures: open, supported, refuted and proved-elsewhere statements kept with their evidence.

A conjecture may carry a falsifier: a small arithmetic claim over integer parameters, such as
``cells(1, n) == 2 ** n``. Falsifiers are read by a restricted syntax walker and never passed to ``eval``,
so a notebook file can be shared without running arbitrary code. Surviving a falsifier test is evidence,
not proof, and this module never assigns the status ``theorem``: a conjecture can only be ``open``,
``supported`` (survived recorded tests), ``refuted`` (a counterexample is recorded) or ``proved-elsewhere``
(a cited reference claims the proof, and the notebook has not re-checked it).

Examples
--------
>>> import tempfile
>>> with tempfile.TemporaryDirectory() as folder:
...     nb = ConjectureNotebook(f"{folder}/conjectures.json")
...     c = nb.add(
...         "Cells of Gr(1, n) number 2**n", parameters={"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n"
...     )
...     found = nb.test(c.id, trials=20, seed=0)
...     print(nb.get(c.id).status, found["counterexample"]["point"])
refuted {'n': 1}
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.core.serialization import load_json, save_json
from amplituhedron.research.citations import format_reference
from amplituhedron.research.falsifiers import FUNCTION_NAMES, check_falsifier, evaluate_falsifier
from amplituhedron.research.references import get_reference

__all__ = ["CONJECTURE_STATUSES", "Conjecture", "ConjectureNotebook"]
__features__ = ("R43",)

CONJECTURE_STATUSES: tuple[str, ...] = ("open", "supported", "refuted", "proved-elsewhere")
_FORMAT_VERSION = 1


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _check_parameters(params: Mapping[str, Sequence[int]]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for name, bounds in params.items():
        if not name.isidentifier() or name in FUNCTION_NAMES:
            raise ValidationError(f"invalid parameter name {name!r}")
        if len(bounds) != 2:
            raise ValidationError(f"parameter {name!r} needs a (low, high) pair")
        low, high = bounds[0], bounds[1]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (low, high)):
            raise ValidationError(f"parameter {name!r} bounds must be integers")
        if low > high:
            raise ValidationError(f"parameter {name!r} has low > high")
        out[name] = (low, high)
    return out


def _sample_points(
    parameters: Mapping[str, tuple[int, int]], trials: int, seed: int
) -> tuple[list[dict[str, int]], str]:
    names = list(parameters)
    ranges = [parameters[name] for name in names]
    total = math.prod(high - low + 1 for low, high in ranges)
    if total <= trials:
        grid = itertools.product(*(range(low, high + 1) for low, high in ranges))
        return [dict(zip(names, combo, strict=True)) for combo in grid], "exhaustive"
    rng = make_rng(seed)
    points = [
        {name: int(rng.integers(low, high + 1)) for name, (low, high) in zip(names, ranges, strict=True)}
        for _ in range(trials)
    ]
    return points, "random"


@dataclass
class Conjecture:
    """One conjecture with its parameter ranges, falsifier and recorded evidence.

    Parameters
    ----------
    id:
        Notebook identifier such as ``"C001"``.
    statement:
        The claim in words.
    parameters:
        Inclusive integer ranges ``name -> (low, high)`` over which the falsifier is tested.
    evidence:
        Recorded entries, each a dictionary with ``description``, ``outcome`` and ``record_id``.
    status:
        One of :data:`CONJECTURE_STATUSES`. The value ``"theorem"`` is never accepted.
    created:
        UTC timestamp, ISO 8601, to the second.
    falsifier:
        Optional arithmetic claim that should hold at every parameter point.
    """

    id: str
    statement: str
    parameters: dict[str, tuple[int, int]] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    status: str = "open"
    created: str = ""
    falsifier: str | None = None

    def __post_init__(self) -> None:
        if self.status not in CONJECTURE_STATUSES:
            raise ValidationError(
                f"status must be one of {CONJECTURE_STATUSES}; a conjecture is never a theorem here"
            )
        self.parameters = _check_parameters(self.parameters)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready dictionary of this conjecture."""
        return {
            "id": self.id,
            "statement": self.statement,
            "parameters": {name: list(bounds) for name, bounds in self.parameters.items()},
            "evidence": [dict(entry) for entry in self.evidence],
            "status": self.status,
            "created": self.created,
            "falsifier": self.falsifier,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Conjecture:
        """Rebuild a conjecture from :meth:`to_dict` output, validating it on the way."""
        try:
            return cls(
                id=str(data["id"]),
                statement=str(data["statement"]),
                parameters={name: tuple(bounds) for name, bounds in data["parameters"].items()},
                evidence=[dict(entry) for entry in data["evidence"]],
                status=str(data["status"]),
                created=str(data["created"]),
                falsifier=data["falsifier"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"malformed conjecture record: {exc}") from exc


class ConjectureNotebook:
    """A JSON-backed notebook of conjectures.

    Every mutating method saves the file immediately, so a session that stops part-way keeps its record.

    Parameters
    ----------
    path:
        Location of the JSON file. It is created on the first change if it does not exist.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     nb = ConjectureNotebook(f"{folder}/c.json")
    ...     c = nb.add("Cells of Gr(1, n) are counted by 2**n - 1", parameters={"n": (1, 5)})
    ...     nb.add_evidence(c.id, "checked by hand for n = 1, 2, 3", "consistent")
    ...     c.status, len(nb)
    ('open', 1)
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._items: dict[str, Conjecture] = {}
        if self.path.exists():
            self._load()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, conjecture_id: object) -> bool:
        return conjecture_id in self._items

    def __iter__(self) -> Iterator[Conjecture]:
        return iter(list(self._items.values()))

    def get(self, conjecture_id: str) -> Conjecture:
        """The conjecture with the given identifier.

        Raises
        ------
        ValidationError
            If no conjecture has that identifier.
        """
        if conjecture_id not in self._items:
            raise ValidationError(f"no conjecture with id {conjecture_id!r}")
        return self._items[conjecture_id]

    def add(
        self,
        statement: str,
        parameters: Mapping[str, Sequence[int]] | None = None,
        falsifier: str | None = None,
    ) -> Conjecture:
        """Record a new open conjecture and return it.

        Raises
        ------
        ValidationError
            If the statement is empty, a parameter range is malformed, or the falsifier uses unsupported
            syntax or names that have no range.
        """
        if not statement.strip():
            raise ValidationError("a conjecture needs a statement")
        params = _check_parameters(parameters or {})
        if falsifier is not None:
            check_falsifier(falsifier, params)
        new_id = f"C{len(self._items) + 1:03d}"
        conjecture = Conjecture(
            id=new_id,
            statement=statement.strip(),
            parameters=params,
            status="open",
            created=_now(),
            falsifier=falsifier,
        )
        self._items[new_id] = conjecture
        self._save()
        return conjecture

    def add_evidence(
        self, conjecture_id: str, description: str, outcome: str, record_id: str | None = None
    ) -> None:
        """Attach a piece of evidence without changing the status."""
        conjecture = self.get(conjecture_id)
        if not description.strip():
            raise ValidationError("evidence needs a description")
        conjecture.evidence.append(
            {
                "description": description.strip(),
                "outcome": outcome,
                "record_id": record_id,
                "recorded": _now(),
            }
        )
        self._save()

    def refute(self, conjecture_id: str, counterexample: Mapping[str, Any]) -> Conjecture:
        """Record a counterexample and set the status to ``refuted``.

        Raises
        ------
        ValidationError
            If the conjecture is recorded as proved elsewhere, or the counterexample is empty.
        """
        conjecture = self.get(conjecture_id)
        if conjecture.status == "proved-elsewhere":
            raise ValidationError(
                f"{conjecture_id} is recorded as proved elsewhere; resolve the conflict first"
            )
        if not counterexample:
            raise ValidationError("a counterexample needs at least one entry")
        conjecture.status = "refuted"
        conjecture.evidence.append(
            {
                "description": "counterexample recorded",
                "outcome": "counterexample",
                "record_id": None,
                "counterexample": dict(counterexample),
                "recorded": _now(),
            }
        )
        self._save()
        return conjecture

    def mark_proved(self, conjecture_id: str, reference_key: str) -> Conjecture:
        """Record that a cited reference proves the statement.

        Raises
        ------
        ValidationError
            If the reference key is unknown, or the conjecture is already refuted.
        """
        conjecture = self.get(conjecture_id)
        get_reference(reference_key)
        if conjecture.status == "refuted":
            raise ValidationError(
                f"{conjecture_id} has a recorded counterexample and cannot be marked proved"
            )
        conjecture.status = "proved-elsewhere"
        conjecture.evidence.append(
            {
                "description": f"proof cited in {reference_key}",
                "outcome": "proved-elsewhere",
                "record_id": None,
                "reference": reference_key,
                "recorded": _now(),
            }
        )
        self._save()
        return conjecture

    def test(self, conjecture_id: str, trials: int = 100, seed: int = 0) -> dict[str, Any]:
        """Run the falsifier over the parameter ranges.

        Small grids are checked exhaustively in lexicographic order; larger ones are sampled with the given
        seed. A failing point refutes the conjecture. Surviving the run is recorded as evidence and moves an
        ``open`` conjecture to ``supported``, which still is not proof.

        Raises
        ------
        ValidationError
            If the conjecture has no falsifier, ``trials`` is below 1, or the falsifier cannot be evaluated.
        """
        conjecture = self.get(conjecture_id)
        if conjecture.falsifier is None:
            raise ValidationError(f"{conjecture_id} has no falsifier to test")
        if trials < 1:
            raise ValidationError("trials must be at least 1")
        points, mode = _sample_points(conjecture.parameters, trials, seed)
        checked = 0
        counterexample: dict[str, Any] | None = None
        for point in points:
            checked += 1
            if not evaluate_falsifier(conjecture.falsifier, point):
                counterexample = {"point": dict(point), "falsifier": conjecture.falsifier}
                break
        if counterexample is not None:
            self.refute(conjecture_id, counterexample)
        else:
            conjecture.evidence.append(
                {
                    "description": f"{mode} check of {checked} points; falsifier held at each",
                    "outcome": "consistent",
                    "record_id": None,
                    "recorded": _now(),
                }
            )
            if conjecture.status == "open":
                conjecture.status = "supported"
            self._save()
        return {
            "id": conjecture_id,
            "mode": mode,
            "checked": checked,
            "counterexample": counterexample,
            "status": conjecture.status,
        }

    def to_markdown(self) -> str:
        """Render every conjecture as Markdown, each with the note that evidence is not proof."""
        lines = ["# Conjectures", ""]
        for conjecture in self._items.values():
            lines.extend(_render(conjecture))
        return "\n".join(lines).rstrip() + "\n"

    def _save(self) -> None:
        data = {"format": _FORMAT_VERSION, "conjectures": [c.to_dict() for c in self._items.values()]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        save_json(data, self.path)

    def _load(self) -> None:
        data = load_json(self.path)
        if not isinstance(data, dict) or data.get("format") != _FORMAT_VERSION:
            raise ValidationError(f"{self.path} is not a conjecture notebook of format {_FORMAT_VERSION}")
        for record in data.get("conjectures", []):
            conjecture = Conjecture.from_dict(record)
            if conjecture.id in self._items:
                raise ValidationError(f"duplicate conjecture id {conjecture.id!r}")
            self._items[conjecture.id] = conjecture


_STATUS_NOTES = {
    "open": "No recorded attempt has yet tested this statement.",
    "supported": "Every recorded test held, which is not a proof.",
    "refuted": "A recorded counterexample shows the statement is false as written.",
    "proved-elsewhere": "A cited reference states a proof; this notebook has not re-checked it.",
}


def _render(conjecture: Conjecture) -> list[str]:
    lines = [f"## {conjecture.id}: {conjecture.statement}", "", f"- **Status:** `{conjecture.status}`"]
    if conjecture.parameters:
        ranges = ", ".join(
            f"{name} in [{low}, {high}]" for name, (low, high) in conjecture.parameters.items()
        )
        lines.append(f"- **Parameters:** {ranges}")
    if conjecture.falsifier is not None:
        lines.append(f"- **Falsifier:** `{conjecture.falsifier}`")
    lines.append(f"- **Created:** {conjecture.created}")
    if conjecture.evidence:
        lines += ["", "Recorded evidence:"]
        lines += [
            f"- {entry.get('description', '')} ({entry.get('outcome', '')})" for entry in conjecture.evidence
        ]
    lines += ["", f"> **Note:** evidence is not proof. {_STATUS_NOTES[conjecture.status]}"]
    if conjecture.status == "proved-elsewhere":
        keys = [e["reference"] for e in conjecture.evidence if e.get("outcome") == "proved-elsewhere"]
        lines.append(f"> Cited: {format_reference(get_reference(keys[-1]))}")
    lines.append("")
    return lines
