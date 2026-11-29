"""Parsing, output and error handling shared by the command-line commands.

This module is private: it is not a command and it is not part of the public API.
Exit codes are ``0`` on success, ``1`` when a requested check does not pass, and ``2``
when the input is invalid; the message of an invalid input goes to standard error.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from amplituhedron.core.errors import AmplituhedronError, ValidationError
from amplituhedron.core.serialization import to_jsonable

__all__: list[str] = []

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_INVALID = 2

Rows = list[list[Fraction]]


def parse_rows(text: str | None, name: str = "matrix") -> Rows:
    """Parse rows written as ``"1,0,-1;0,1,3"`` into exact fractions.

    Raises
    ------
    ValidationError
        If the text is empty, a value is not a number, or the rows differ in length.
    """
    if text is None or not text.strip():
        raise ValidationError(f"{name} must not be empty")
    rows: Rows = []
    for raw in text.split(";"):
        try:
            rows.append([Fraction(cell.strip()) for cell in raw.split(",")])
        except (ValueError, ZeroDivisionError) as exc:
            raise ValidationError(f"{name} has a value that is not a number: {raw.strip()!r}") from exc
    if len({len(row) for row in rows}) != 1:
        raise ValidationError(f"every row of {name} must have the same number of entries")
    return rows


def parse_vector(text: str | None, name: str, length: int) -> list[Fraction]:
    """Parse one row of exactly *length* entries, such as ``"x,y"``."""
    rows = parse_rows(text, name)
    if len(rows) != 1 or len(rows[0]) != length:
        raise ValidationError(f"{name} must be one point with {length} coordinates")
    return rows[0]


def _rows_from_json(path: str, name: str) -> Rows:
    """Read rows from a JSON file: a list of lists, or an object with the key *name*."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read {name} from {path}: {exc}") from exc
    if isinstance(data, dict):
        data = data.get(name)
    if not isinstance(data, list) or not data or not all(isinstance(row, list) and row for row in data):
        raise ValidationError(f"{name} in {path} must be a non-empty JSON list of rows")
    try:
        rows = [[Fraction(str(value)) for value in row] for row in data]
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"{name} in {path} has a value that is not a number") from exc
    if len({len(row) for row in rows}) != 1:
        raise ValidationError(f"every row of {name} in {path} must have the same number of entries")
    return rows


def read_matrix(args: argparse.Namespace, name: str = "matrix") -> Rows:
    """The matrix given with ``--matrix`` or ``--file``, never both."""
    text = getattr(args, "matrix", None)
    path = getattr(args, "file", None)
    if text is not None and path is not None:
        raise ValidationError("give either --matrix or --file, not both")
    if path is not None:
        return _rows_from_json(path, name)
    if text is None:
        raise ValidationError(f'give the {name} with --matrix "1,0;0,1" or --file path.json')
    return parse_rows(text, name)


def add_matrix_options(parser: argparse.ArgumentParser) -> None:
    """The ``--matrix``, ``--file`` and ``--json`` options shared by matrix commands."""
    parser.add_argument(
        "--matrix",
        help=(
            'rows separated by ";", entries by ","; e.g. "1,0,-1,-2;0,1,3,4". If the first entry is '
            "negative, write --matrix=-1,0;... so that the value is not read as an option."
        ),
    )
    parser.add_argument("--file", help="JSON file holding the matrix as a list of rows")
    add_json(parser)


def add_json(parser: argparse.ArgumentParser) -> None:
    """The ``--json`` flag."""
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")


def fraction_text(value: Any) -> str:
    """A number as text, exact for fractions."""
    return str(value)


def format_rows(rows: Sequence[Sequence[Any]]) -> list[str]:
    """One text line per matrix row."""
    return [", ".join(fraction_text(value) for value in row) for row in rows]


def emit(args: argparse.Namespace, payload: dict[str, Any], lines: Sequence[str]) -> None:
    """Print the JSON payload with ``--json``, otherwise the text lines."""
    if getattr(args, "json", False):
        print(json.dumps(to_jsonable(payload), sort_keys=True))
        return
    for line in lines:
        print(line)


def check_shape(rows: Rows, k: int | None, n: int | None) -> None:
    """Check the rows against the ``--k`` and ``--n`` options when they are given."""
    if k is not None and k != len(rows):
        raise ValidationError(f"the matrix has {len(rows)} rows but --k is {k}")
    if n is not None and n != len(rows[0]):
        raise ValidationError(f"the matrix has {len(rows[0])} columns but --n is {n}")


def command(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """Wrap a command: invalid input prints one error line on standard error and returns 2."""

    @functools.wraps(run)
    def wrapper(args: argparse.Namespace) -> int:
        try:
            return int(run(args) or EXIT_OK)
        except (AmplituhedronError, ValueError) as exc:
            print(f"amplituhedron: error: {exc}", file=sys.stderr)
            return EXIT_INVALID

    return wrapper
