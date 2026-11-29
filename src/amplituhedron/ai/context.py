"""Compact text descriptions of laboratory objects for use as model context.

A model can only reason about an object it has been shown. :func:`describe_object` writes down what matters
about a matrix, a positroid cell, a symbolic expression, a result or an experiment record in a few lines,
with exact entries when the object is small and summary statistics when it is large. :func:`build_context`
joins several descriptions under headings and keeps the whole within a character budget by shortening the
largest descriptions first. Whatever is shortened or left out is said explicitly in the text, so that
neither the model nor the reader mistakes a summary for the full object.

Examples
--------
>>> print(describe_object([[1, 0, -1, -2], [0, 1, 3, 4]]))
matrix with 2 rows and 4 columns (exact entries)
[1, 0, -1, -2]
[0, 1, 3, 4]
>>> from amplituhedron.positroids.affine import AffinePermutation
>>> print(describe_object(AffinePermutation((2, 5, 4, 7))))
positroid cell of the totally nonnegative Grassmannian Gr(2, 4)
window values: (2, 5, 4, 7)
one-line notation: (2, 1, 4, 3)
dimension: 2
Grassmann necklace: (1, 3), (2, 3), (1, 3), (1, 4)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np
import sympy

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Result
from amplituhedron.experiments.runner import ExperimentRecord
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.necklace import necklace_from_affine

__all__ = ["build_context", "context_hash", "describe_object"]

__features__ = ("AI18",)

_SMALL_MATRIX = 64
_PREVIEW_ROWS = 3
_PREVIEW_COLUMNS = 6
_MIN_CHARS = 80
_NUMERIC = (int, float, Fraction, np.integer, np.floating)


def describe_object(obj: Any, max_chars: int = 2000) -> str:
    """Describe an object in compact text of at most ``max_chars`` characters.

    Matrices
        The shape and, for at most 64 entries, every entry; otherwise the minimum, the maximum, the numbers
        of zero and negative entries and the top-left block, with a note that entries were omitted.
    Positroid cells
        Window values, one-line notation, dimension and Grassmann necklace.
    Symbolic expressions
        The expression and its free symbols.
    Results
        The status, the method and the described value.
    Experiment records
        Identifier, task, parameters, status, duration and outputs.
    Anything else
        Compact JSON for plain data (fractions are written ``p/q``), otherwise the text of the object.

    A description that is longer than ``max_chars`` is cut and ends with a note that says how much is
    missing.

    Raises
    ------
    ValidationError
        If ``max_chars`` is smaller than 80.
    """
    _check_size(max_chars, "max_chars")
    return _clip(_describe(obj), max_chars)


def build_context(objects: Mapping[str, Any], budget_chars: int = 6000) -> str:
    """Describe several named objects under headings, within a total budget of characters.

    Each object gets a section ``## name`` followed by its description. When the sections do not fit, the
    longest descriptions are shortened first, each with its own note, and a final line lists what was
    shortened, largest first.

    Raises
    ------
    ValidationError
        If the budget is too small to say anything about every object.

    Examples
    --------
    >>> print(build_context({"k": 2, "window": (2, 5, 4, 7)}))
    ## k
    2
    <BLANKLINE>
    ## window
    [2, 5, 4, 7]
    """
    _check_size(budget_chars, "budget_chars")
    if not isinstance(objects, Mapping):
        raise ValidationError("build_context needs a mapping from names to objects")
    names = [str(name) for name in objects]
    texts = {str(name): _describe(obj) for name, obj in objects.items()}
    if not names:
        return ""
    fixed = sum(len(f"## {name}\n") for name in names) + 2 * (len(names) - 1)
    shortened: list[str] = []
    if fixed + sum(len(text) for text in texts.values()) > budget_chars:
        note = "\n\nShortened to fit the context budget: " + ", ".join(names)
        cap = _fair_share([len(text) for text in texts.values()], budget_chars - fixed - len(note))
        if cap < _MIN_CHARS:
            raise ValidationError(
                f"a budget of {budget_chars} characters is too small for {len(names)} object(s)"
            )
        shortened = sorted(
            (name for name in names if len(texts[name]) > cap), key=lambda name: -len(texts[name])
        )
        texts = {name: _clip(text, cap) for name, text in texts.items()}
    context = "\n\n".join(f"## {name}\n{texts[name]}" for name in names)
    if shortened:
        context += "\n\nShortened to fit the context budget: " + ", ".join(shortened)
    return context


def context_hash(context: str) -> str:
    """SHA-256 of a context string (hexadecimal), for transcripts and caches.

    Examples
    --------
    >>> context_hash("## k") == context_hash("## k"), len(context_hash(""))
    (True, 64)
    """
    if not isinstance(context, str):
        raise ValidationError("context_hash needs the context text")
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def _check_size(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < _MIN_CHARS:
        raise ValidationError(f"{label} must be an integer of at least {_MIN_CHARS}, got {value!r}")


def _clip(text: str, limit: int) -> str:
    """Cut a text to ``limit`` characters, ending with a note that says how much was left out."""
    if len(text) <= limit:
        return text
    note = f"\n[truncated: {len(text)} characters in full, only the first part is shown]"
    return text[: max(limit - len(note), 0)].rstrip() + note


def _fair_share(lengths: list[int], available: int) -> int:
    """The largest cap such that the lengths, each cut to the cap, fit into ``available``."""
    remaining, count = available, len(lengths)
    for length in sorted(lengths):
        if length * count > remaining:
            break
        remaining -= length
        count -= 1
    return remaining // max(count, 1)


def _describe(obj: Any) -> str:
    if isinstance(obj, Result):
        return _describe_result(obj)
    if isinstance(obj, AffinePermutation):
        return _describe_cell(obj)
    if isinstance(obj, ExperimentRecord):
        return _describe_record(obj)
    rows = _matrix_rows(obj)
    if rows is not None:
        return _describe_matrix(rows)
    if isinstance(obj, sympy.Basic):
        symbols = sorted(str(symbol) for symbol in obj.free_symbols)
        return f"expression: {obj}\nfree symbols: {', '.join(symbols) if symbols else 'none'}"
    return _plain(obj)


def _plain(obj: Any) -> str:
    """Compact JSON of plain data with exact fractions written ``p/q``; the text of anything else."""
    simple = _simple(obj)
    return simple if isinstance(simple, str) else json.dumps(simple, ensure_ascii=False)


def _simple(node: Any) -> Any:
    """Reduce nested data to JSON types that read naturally; unknown leaves become their text."""
    if node is None or isinstance(node, bool | int | float | str):
        return node
    if isinstance(node, Enum):
        return node.value
    if isinstance(node, np.generic):
        return node.item()
    if isinstance(node, np.ndarray):
        return node.tolist()
    if isinstance(node, Mapping):
        return {str(key): _simple(value) for key, value in node.items()}
    if isinstance(node, list | tuple):
        return [_simple(item) for item in node]
    if isinstance(node, set | frozenset):
        return sorted((_simple(item) for item in node), key=repr)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return {f.name: _simple(getattr(node, f.name)) for f in dataclasses.fields(node)}
    return str(node)


def _describe_result(result: Result[Any]) -> str:
    provenance = result.provenance
    lines = [f"result with status {provenance.status.value} (method: {provenance.method})"]
    if provenance.assumptions:
        lines.append("assumptions: " + "; ".join(provenance.assumptions))
    if provenance.references:
        lines.append("references: " + ", ".join(f"[{key}]" for key in provenance.references))
    lines.append("value: " + _describe(result.value))
    return "\n".join(lines)


def _describe_cell(cell: AffinePermutation) -> str:
    necklace = ", ".join(str(tuple(subset)) for subset in necklace_from_affine(cell))
    return "\n".join(
        [
            f"positroid cell of the totally nonnegative Grassmannian Gr({cell.k}, {cell.n})",
            f"window values: {tuple(cell.values)}",
            f"one-line notation: {tuple(cell.one_line())}",
            f"dimension: {cell.dimension()}",
            f"Grassmann necklace: {necklace}",
        ]
    )


def _describe_record(record: ExperimentRecord) -> str:
    config = record.config
    lines = [
        f"experiment record {record.id}",
        f"name: {config.name}; task: {config.task}; status: {record.status}; seed: {config.seed}",
        f"duration: {record.duration:.3f} s; started: {record.started}",
        "parameters: " + _plain(config.parameters),
        "outputs: " + _plain(record.outputs),
    ]
    if record.validation:
        lines.append("validation: " + _plain(record.validation))
    return "\n".join(lines)


def _matrix_rows(obj: Any) -> list[list[Any]] | None:
    """The rows of a matrix-like object, or ``None`` when the object is not a matrix."""
    if isinstance(obj, sympy.MatrixBase):
        return [list(row) for row in obj.tolist()]
    if isinstance(obj, np.ndarray):
        if obj.ndim == 1:
            return [obj.tolist()] if obj.size else None
        return obj.tolist() if obj.ndim == 2 and obj.size else None
    if not isinstance(obj, list | tuple) or not obj:
        return None
    if not all(isinstance(row, list | tuple) and len(row) == len(obj[0]) and row for row in obj):
        return None
    entries = [x for row in obj for x in row]
    if not all(isinstance(x, (*_NUMERIC, sympy.Basic)) and not isinstance(x, bool) for x in entries):
        return None
    return [list(row) for row in obj]


def _entry(x: Any) -> str:
    if isinstance(x, sympy.Rational):
        return str(x)
    if isinstance(x, float | np.floating | sympy.Float):
        return f"{float(x):.6g}"
    return str(x)


def _describe_matrix(rows: list[list[Any]]) -> str:
    height, width = len(rows), len(rows[0])
    entries = [x for row in rows for x in row]
    numeric = all(isinstance(x, _NUMERIC) or (isinstance(x, sympy.Basic) and x.is_real) for x in entries)
    exact = not any(isinstance(x, float | np.floating | sympy.Float) for x in entries)
    kind = "exact entries" if exact else "floating-point entries"
    if not numeric:
        kind = "complex entries" if any(isinstance(x, complex) for x in entries) else "symbolic entries"
    lines = [f"matrix with {height} rows and {width} columns ({kind})"]
    if height * width <= _SMALL_MATRIX:
        return "\n".join(lines + ["[" + ", ".join(_entry(x) for x in row) + "]" for row in rows])
    if numeric:
        zeros = sum(1 for x in entries if x == 0)
        negative = sum(1 for x in entries if x < 0)
        lines.append(
            f"minimum {_entry(min(entries))}, maximum {_entry(max(entries))}, "
            f"{zeros} zero entries, {negative} negative entries"
        )
    else:
        symbols = sorted({str(s) for x in entries if isinstance(x, sympy.Basic) for s in x.free_symbols})
        lines.append("free symbols: " + (", ".join(symbols) if symbols else "none"))
    shown_rows, shown_columns = min(height, _PREVIEW_ROWS), min(width, _PREVIEW_COLUMNS)
    lines.append(f"top-left block of {shown_rows} rows and {shown_columns} columns:")
    lines += ["[" + ", ".join(_entry(x) for x in row[:shown_columns]) + "]" for row in rows[:shown_rows]]
    hidden = height * width - shown_rows * shown_columns
    lines.append(f"[truncated: {hidden} of {height * width} entries are not shown]")
    return "\n".join(lines)
