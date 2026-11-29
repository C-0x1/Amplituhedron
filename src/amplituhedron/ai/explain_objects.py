"""Explanations of matrices, positroid cells and plabic graphs, built on facts the laboratory computes first.

Each function computes its facts with ordinary laboratory code, records every computation as evidence and
passes the facts to the model, which only writes the explanation. A number in the explanation that the
computations do not support keeps the answer at the label ``unverified``.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> client = mock_client(["The cell is the top cell, of dimension 4."])
>>> explain_matrix([[1, 1, 1, 1], [0, 1, 2, 3]], client=client).label.value
'verified-by-computation'
"""

from __future__ import annotations

from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.types import Subset, to_exact
from amplituhedron.grassmannian.positivity import classify, vanishing_minors
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.positroids.bridges import bridge_decomposition
from amplituhedron.positroids.cell_dimension import dimension_by_le
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.positroids.le_network import le_of_affine
from amplituhedron.positroids.necklace import necklace_from_affine
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import face_labels

__all__ = ["EXPLAIN_OBJECT_PROMPT", "explain_cell", "explain_matrix", "explain_plabic"]
__features__ = ("AI22",)

EXPLAIN_OBJECT_PROMPT = register_prompt(
    PromptTemplate(
        "explain-object",
        "1",
        "Explain the object below to a researcher in three short paragraphs. Use only the computed facts "
        "listed here; do not add numbers or claims that are not in the list, and cite no sources.\n\n"
        "Object: {{subject}}\n\nComputed facts:\n{{facts}}",
    )
)
"""The shared prompt template of the explanations of this module."""


def _record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments, "result": result}


def _subset(labels: Subset) -> str:
    return "{" + ",".join(str(label) for label in labels) + "}"


def _lines(facts: list[tuple[str, str]]) -> str:
    return "\n".join(f"- {label} {value}" for label, value in facts)


def explain_matrix(C: Any, client: SupportsComplete | None = None) -> AIResult:
    """Explain a matrix through its positivity class, positroid cell, dimension and vanishing minors.

    Parameters
    ----------
    C
        A full-rank ``k x n`` matrix with exact entries.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The explanation, labelled by the computations it repeats.
    """
    matrix = to_exact(C)
    k, n = len(matrix), len(matrix[0])
    positivity = classify(matrix)
    cell = cell_of(matrix)
    minors = vanishing_minors(matrix)
    dimension = cell.dimension()
    facts = [
        ("shape", f"{k} x {n}"),
        ("classification", positivity.value),
        ("cell window", str(cell.values)),
        ("dimension", str(dimension)),
        ("vanishing minors", ", ".join(_subset(I) for I in minors) or "none"),
    ]
    evidence = [
        _record("classify", {"shape": [k, n]}, positivity.value),
        _record("cell_of", {"shape": [k, n]}, list(cell.values)),
        _record("dimension", {"window": list(cell.values)}, dimension),
        _record("vanishing_minors", {"shape": [k, n]}, [list(I) for I in minors]),
    ]
    return run_copilot(
        "AI22",
        EXPLAIN_OBJECT_PROMPT.name,
        {"subject": f"a {k} x {n} matrix in the Grassmannian", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )


def explain_cell(
    f: AffinePermutation | list[int] | tuple[int, ...], client: SupportsComplete | None = None
) -> AIResult:
    """Explain a positroid cell through its necklace, Le-diagram, bridges and boundary cells.

    Parameters
    ----------
    f
        The bounded affine permutation of the cell, or its window ``(f(1), ..., f(n))``.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The explanation, labelled by the computations it repeats.
    """
    cell = as_affine(f)
    necklace = necklace_from_affine(cell)
    diagram = le_of_affine(cell)
    bridges = bridge_decomposition(cell).bridges
    boundaries = boundary_cells(cell)
    dimension = cell.dimension()
    check = dimension_by_le(cell)
    rows = " / ".join("".join(str(x) for x in row) for row in diagram.fill) or "empty"
    facts = [
        ("window", str(cell.values)),
        ("dimension", str(dimension)),
        ("dimension from the Le-diagram", str(check)),
        ("necklace", " ".join(_subset(B) for B in necklace)),
        ("Le-diagram rows", rows),
        ("bridges", ", ".join(f"({a},{b})" for a, b in bridges) or "none"),
        ("boundary cells", str(len(boundaries))),
        ("boundary windows", "; ".join(str(b.values) for b in boundaries) or "none"),
    ]
    evidence = [
        _record("dimension", {"window": list(cell.values)}, dimension),
        _record("dimension_by_le", {"window": list(cell.values)}, check),
        _record("necklace_from_affine", {"window": list(cell.values)}, [list(B) for B in necklace]),
        _record("bridge_decomposition", {"window": list(cell.values)}, [list(b) for b in bridges]),
        _record("boundary_cells", {"window": list(cell.values)}, [list(b.values) for b in boundaries]),
    ]
    return run_copilot(
        "AI22",
        EXPLAIN_OBJECT_PROMPT.name,
        {"subject": f"the positroid cell with window {cell.values}", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )


def explain_plabic(
    f: AffinePermutation | list[int] | tuple[int, ...], client: SupportsComplete | None = None
) -> AIResult:
    """Explain the reduced plabic graph of a positroid cell through its counts, faces and trips.

    Parameters
    ----------
    f
        The bounded affine permutation of the cell, or its window.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The explanation, labelled by the computations it repeats.
    """
    cell = as_affine(f)
    graph = PlabicGraph.from_affine(cell)
    counts = graph.counts()
    labels = face_labels(graph, cell)
    trip = graph.trip_permutation()
    reduced = graph.is_reduced()
    facts = [
        ("internal vertices", str(counts["internal_vertices"])),
        ("edges", str(counts["edges"])),
        ("faces", str(counts["faces"])),
        ("face labels", ", ".join(_subset(I) for I in labels) or "none"),
        ("trip permutation", str(trip)),
        ("reduced", "yes" if reduced else "no"),
    ]
    evidence = [
        _record("plabic_counts", {"window": list(cell.values)}, counts),
        _record("face_labels", {"window": list(cell.values)}, [list(I) for I in labels]),
        _record("trip_permutation", {"window": list(cell.values)}, list(trip)),
    ]
    return run_copilot(
        "AI22",
        EXPLAIN_OBJECT_PROMPT.name,
        {"subject": f"the plabic graph of the cell with window {cell.values}", "facts": _lines(facts)},
        client=client,
        evidence=evidence,
    )
