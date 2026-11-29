"""Counterexample hunts: the laboratory runs every trial, and the model at most proposes ranges.

:func:`hunt` tests the falsifier of a conjecture in a
:class:`~amplituhedron.research.conjectures.ConjectureNotebook` over parameter points. The points come from a
grid, from a seeded random sample, or, with the strategy ``"model"``, from ranges that the model proposes. The
model's ranges are clipped to the notebook's ranges before the laboratory uses them, and a parameter the
notebook does not have is ignored. The falsifier is evaluated by
:func:`~amplituhedron.research.falsifiers.evaluate_falsifier`. A failing point is recorded in the
notebook as a counterexample; a hunt that survives is recorded as evidence and leaves the status as it was.

Examples
--------
>>> import tempfile
>>> from amplituhedron.ai.mock import mock_client
>>> from amplituhedron.research.conjectures import ConjectureNotebook
>>> with tempfile.TemporaryDirectory() as folder:
...     notebook = ConjectureNotebook(f"{folder}/c.json")
...     claim = notebook.add("cells(1, n) == 2**n", {"n": (1, 6)}, falsifier="cells(1, n) == 2 ** n")
...     result = hunt(claim.id, notebook, client=mock_client(["The hunt refutes the claim at n = 1."]))
...     notebook.get(claim.id).status
'refuted'
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng
from amplituhedron.research.conjectures import ConjectureNotebook
from amplituhedron.research.falsifiers import evaluate_falsifier

__all__ = ["HUNT_STRATEGIES", "RANGE_PROMPT", "RANGE_SCHEMA", "REPORT_PROMPT", "hunt"]
__features__ = ("AI28",)

HUNT_STRATEGIES: tuple[str, ...] = ("grid", "random", "model")
"""The ways :func:`hunt` chooses its parameter points."""

RANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ranges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "low": {"type": "integer"},
                    "high": {"type": "integer"},
                },
                "required": ["name", "low", "high"],
            },
        }
    },
    "required": ["ranges"],
}
"""The JSON Schema of the ranges that the model proposes."""

RANGE_PROMPT = register_prompt(
    PromptTemplate(
        "hunt-ranges",
        "1",
        "Propose integer ranges to search for a counterexample to the conjecture below. Propose only the "
        "parameters listed; the laboratory clips every range to the range of the notebook. Reply with JSON "
        "records of name, low and high.\n\nConjecture: {{statement}}\nParameters: {{parameters}}",
    )
)
"""The prompt template that asks the model for search ranges."""

REPORT_PROMPT = register_prompt(
    PromptTemplate(
        "hunt-report",
        "1",
        "Report the outcome of a counterexample hunt for the conjecture below in two or three sentences. A "
        "hunt that finds no counterexample is evidence, not a proof; say so. Use only the outcome given.\n\n"
        "Conjecture: {{statement}}\nStrategy: {{strategy}}\nOutcome: {{outcome}}",
    )
)
"""The prompt template of the report of a hunt."""

_FEATURE = "AI28"


def _record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments, "result": result}


def _describe(ranges: Mapping[str, tuple[int, int]]) -> str:
    return ", ".join(f"{name} in [{low}, {high}]" for name, (low, high) in ranges.items()) or "none"


def _clip(
    ranges: Mapping[str, tuple[int, int]], proposal: Mapping[str, Any]
) -> tuple[dict[str, tuple[int, int]], list[str]]:
    clipped = dict(ranges)
    notes: list[str] = []
    for item in proposal.get("ranges", []):
        name = str(item["name"])
        if name not in ranges:
            notes.append(f"model range for unknown parameter {name!r} was ignored")
            continue
        low = max(int(item["low"]), ranges[name][0])
        high = min(int(item["high"]), ranges[name][1])
        if low > high:
            notes.append(f"model range for {name!r} lies outside the notebook range and was ignored")
            continue
        clipped[name] = (low, high)
    return clipped, notes


def _points(
    ranges: Mapping[str, tuple[int, int]], strategy: str, budget: int, seed: int
) -> Iterator[dict[str, int]]:
    names = list(ranges)
    if strategy == "random":
        rng = make_rng(seed)
        for _ in range(budget):
            yield {name: int(rng.integers(low, high + 1)) for name, (low, high) in ranges.items()}
        return
    grid = itertools.product(*(range(low, high + 1) for low, high in ranges.values()))
    for combo in itertools.islice(grid, budget):
        yield dict(zip(names, combo, strict=True))


def hunt(
    conjecture_id: str,
    notebook: ConjectureNotebook,
    strategy: str = "grid",
    budget: int = 200,
    seed: int = 0,
    client: SupportsComplete | None = None,
) -> AIResult:
    """Search for a counterexample to a conjecture and record the outcome in the notebook.

    Parameters
    ----------
    conjecture_id
        The identifier of a conjecture of the notebook that has a falsifier.
    notebook
        The notebook that holds the conjecture; a counterexample or the survived run is recorded in it.
    strategy
        ``"grid"`` tests the points of the notebook ranges in lexicographic order, ``"random"`` samples points
        with ``seed``, and ``"model"`` searches a grid over the ranges the model proposes, clipped to the
        notebook ranges.
    budget
        The largest number of parameter points tested.
    seed
        The seed of the random sample.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The report of the hunt in words. Its evidence holds the report with the first counterexample, or the
        number of points that survived.

    Raises
    ------
    ValidationError
        If the strategy is unknown, the budget is below 1, or the conjecture has no falsifier.
    """
    if strategy not in HUNT_STRATEGIES:
        raise ValidationError(f"strategy must be one of {HUNT_STRATEGIES}, not {strategy!r}")
    if budget < 1:
        raise ValidationError("budget must be at least 1")
    conjecture = notebook.get(conjecture_id)
    if conjecture.falsifier is None:
        raise ValidationError(f"{conjecture_id} has no falsifier to hunt with")
    ranges: dict[str, tuple[int, int]] = dict(conjecture.parameters)
    evidence: list[dict[str, Any]] = []
    notes: list[str] = []
    if strategy == "model":
        proposal = run_copilot(
            _FEATURE,
            RANGE_PROMPT.name,
            {"statement": conjecture.statement, "parameters": _describe(ranges)},
            client=client,
            schema=RANGE_SCHEMA,
        )
        ranges, notes = _clip(ranges, proposal.data or {})
    tested = 0
    unevaluable = 0
    counterexample: dict[str, int] | None = None
    for point in _points(ranges, strategy, budget, seed):
        try:
            holds = evaluate_falsifier(conjecture.falsifier, point)
        except ValidationError:
            unevaluable += 1
            continue
        tested += 1
        if not holds:
            counterexample = dict(point)
            break
    report = {
        "conjecture": conjecture_id,
        "strategy": strategy,
        "ranges": {name: list(bounds) for name, bounds in ranges.items()},
        "points_tested": tested,
        "unevaluable_points": unevaluable,
        "counterexample": counterexample,
    }
    if counterexample is not None:
        notebook.refute(conjecture_id, {"point": counterexample, "falsifier": conjecture.falsifier})
        outcome = f"a counterexample at {counterexample}"
    else:
        notebook.add_evidence(conjecture_id, f"{strategy} hunt survived {tested} points", "consistent")
        outcome = f"no counterexample in {tested} points"
    evidence.append(
        _record(
            "hunt",
            {"conjecture": conjecture_id, "strategy": strategy, "budget": budget, "seed": seed},
            report,
        )
    )
    result = run_copilot(
        _FEATURE,
        REPORT_PROMPT.name,
        {"statement": conjecture.statement, "strategy": strategy, "outcome": outcome},
        client=client,
        evidence=evidence,
    )
    return replace(result, warnings=[*result.warnings, *notes])
