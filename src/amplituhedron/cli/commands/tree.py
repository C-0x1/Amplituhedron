"""``amplituhedron tree``: the amplituhedron map and membership for (n, k, m).

Examples
--------
::

    amplituhedron tree map --k 2 --n 5 --m 2 --matrix "1,0,-1,-2,-3;0,1,3,4,5"
    amplituhedron tree membership --k 2 --n 5 --m 2 --matrix "1,2,3,4;0,1,2,3" --json

Without ``--data`` the external data is the moment curve on ``n`` points, which is positive.
"""

from __future__ import annotations

import argparse
from typing import Any

from amplituhedron.cli._parsing import (
    EXIT_OK,
    add_matrix_options,
    command,
    emit,
    format_rows,
    parse_rows,
    read_matrix,
)
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.sdk.lab import Lab

__all__ = ["register", "run"]


def register(subparsers: Any) -> None:
    """Attach the ``tree`` command with its two actions."""
    parser = subparsers.add_parser("tree", help="the amplituhedron map and membership for (n, k, m)")
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)
    for name, text in (
        ("map", "the image Y = C Z of a totally nonnegative C"),
        ("membership", "whether a point Y lies in the amplituhedron"),
    ):
        action = actions.add_parser(name, help=text)
        action.add_argument("--k", type=int, required=True, help="rank k")
        action.add_argument("--n", type=int, required=True, help="number of external points n")
        action.add_argument("--m", type=int, required=True, help="parameter m; 2 and 4 are the usual choices")
        add_matrix_options(action)
        action.add_argument("--data", default=None, help="external data Z as rows (optional)")
    parser.set_defaults(func=run)


@command
def run(args: argparse.Namespace) -> int:
    """Run the action selected on the command line."""
    lab = Lab(AmplituhedronParams(args.n, args.k, args.m))
    data = None if args.data is None else parse_rows(args.data, "data")
    matrix = read_matrix(args)
    if args.action == "map":
        image = lab.point(matrix, data)
        emit(args, {"k": args.k, "n": args.n, "m": args.m, "point": image}, format_rows(image))
        return EXIT_OK
    summary = lab.membership(matrix, data)
    verdict = "inside the amplituhedron" if summary.inside else "outside the amplituhedron"
    lines = [verdict, f"status: {summary.provenance.status.value} ({summary.provenance.method})"]
    emit(args, summary.to_dict(), lines)
    return EXIT_OK
