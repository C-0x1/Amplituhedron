"""``amplituhedron cells``: count, list and describe the positroid cells of Gr(k, n).

Examples
--------
::

    amplituhedron cells count --k 2 --n 4 --json
    amplituhedron cells info --k 2 --n 4 --cell "3,4,5,6"

A cell is given by its affine window ``(f(1), ..., f(n))``, as printed by ``cells list``.
"""

from __future__ import annotations

import argparse
from typing import Any

from amplituhedron.cli._parsing import EXIT_OK, add_json, command, emit, parse_rows
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import count_cells, enumerate_cells

__all__ = ["register", "run"]


def register(subparsers: Any) -> None:
    """Attach the ``cells`` command with its three actions."""
    parser = subparsers.add_parser("cells", help="count, list and describe positroid cells of Gr(k, n)")
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)
    for name, text in (
        ("count", "the number of positroid cells"),
        ("list", "the affine window of every cell, as accepted by info"),
        ("info", "the dimension and statistics of one cell"),
    ):
        action = actions.add_parser(name, help=text)
        action.add_argument("--k", type=int, required=True, help="rank k")
        action.add_argument("--n", type=int, required=True, help="number of columns n")
        if name == "info":
            action.add_argument("--cell", required=True, help='affine window, e.g. "3,4,5,6"')
        add_json(action)
    parser.set_defaults(func=run)


@command
def run(args: argparse.Namespace) -> int:
    """Run the action selected on the command line."""
    if args.action == "count":
        count = count_cells(args.k, args.n)
        emit(args, {"count": count}, [str(count)])
        return EXIT_OK
    if args.action == "list":
        windows = [list(cell.values) for cell in enumerate_cells(args.k, args.n)]
        emit(args, {"k": args.k, "n": args.n, "cells": windows}, [", ".join(map(str, w)) for w in windows])
        return EXIT_OK
    return _info(args)


def _info(args: argparse.Namespace) -> int:
    values = parse_rows(args.cell, "cell")
    if len(values) != 1 or any(value.denominator != 1 for value in values[0]):
        raise ValidationError('--cell must be one list of integers, such as "3,4,5,6"')
    cell = AffinePermutation(tuple(int(value) for value in values[0]))
    if cell.k != args.k or cell.n != args.n:
        raise ValidationError(f"the cell is in Gr({cell.k}, {cell.n}), not Gr({args.k}, {args.n})")
    payload = {
        "k": cell.k,
        "n": cell.n,
        "window": list(cell.values),
        "permutation": list(cell.one_line()),
        "dimension": cell.dimension(),
        "length": cell.length(),
        "loops": list(cell.loops()),
        "coloops": list(cell.coloops()),
    }
    lines = [
        f"cell in Gr({cell.k}, {cell.n}) with window {', '.join(map(str, cell.values))}",
        f"dimension {cell.dimension()}; length {cell.length()} (codimension in Gr({cell.k}, {cell.n}))",
        f"loops {list(cell.loops())}, coloops {list(cell.coloops())}",
    ]
    emit(args, payload, lines)
    return EXIT_OK
