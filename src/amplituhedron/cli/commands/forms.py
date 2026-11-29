"""``amplituhedron forms``: canonical functions of a polygon and of the m = 2 amplituhedron.

Examples
--------
::

    amplituhedron forms polygon --points "0,0;1,0;1,1;0,1" --at "0.5,0.25"
    amplituhedron forms m2 --k 2 --n 5 --json

``polygon`` takes the vertices in counter-clockwise order and evaluates the canonical function
of their convex hull at a point; ``m2`` evaluates the m = 2 canonical function at a point of
the amplituhedron, by default the image of a seeded positive matrix.
"""

from __future__ import annotations

import argparse
from typing import Any

from amplituhedron.cli._parsing import (
    EXIT_OK,
    add_json,
    add_matrix_options,
    command,
    emit,
    parse_rows,
    parse_vector,
    read_matrix,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.sdk.lab import Lab
from amplituhedron.tree.external_data import is_positive_data

__all__ = ["register", "run"]


def register(subparsers: Any) -> None:
    """Attach the ``forms`` command with its two actions."""
    parser = subparsers.add_parser(
        "forms", help="canonical functions of a polygon and of the m = 2 amplituhedron"
    )
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)

    polygon = actions.add_parser("polygon", help="canonical function of a convex polygon at a point")
    polygon.add_argument("--points", required=True, help='vertices "x,y;x,y;..." in counter-clockwise order')
    polygon.add_argument("--at", required=True, help='the point "x,y" at which to evaluate')
    add_json(polygon)

    m2 = actions.add_parser("m2", help="the m = 2 canonical function at a point of A(n, k, 2)")
    m2.add_argument("--k", type=int, default=2, help="rank k (default 2)")
    m2.add_argument("--n", type=int, default=5, help="number of external points n (default 5)")
    m2.add_argument("--seed", type=int, default=None, help="seed for the default point")
    add_matrix_options(m2)

    parser.set_defaults(func=run)


@command
def run(args: argparse.Namespace) -> int:
    """Run the action selected on the command line."""
    if args.action == "polygon":
        return _polygon(args)
    return _m2(args)


def _polygon(args: argparse.Namespace) -> int:
    vertices = parse_rows(args.points, "points")
    if any(len(vertex) != 2 for vertex in vertices):
        raise ValidationError("each vertex of --points must have two coordinates, x and y")
    Z = [[1, x, y] for x, y in vertices]
    if not is_positive_data(Z):
        raise ValidationError(
            "the vertices must be in convex position, listed counter-clockwise, "
            "so that the ordered triangles are positive"
        )
    point = parse_vector(args.at, "at", 2)
    Y = [1, point[0], point[1]]
    lab = Lab(AmplituhedronParams(len(vertices), 1, 2))
    value = lab.canonical_function(Y, Z)
    inside = lab.membership([Y], Z).inside
    payload = {
        "form": value.form,
        "value": value.value,
        "inside": inside,
        "status": value.provenance.status.value,
    }
    lines = [
        f"canonical function at ({args.at}): {value.value}",
        "the point is inside the polygon" if inside else "the point is outside the polygon",
        f"status: {value.provenance.status.value} ({value.provenance.method})",
    ]
    emit(args, payload, lines)
    return EXIT_OK


def _m2(args: argparse.Namespace) -> int:
    lab = Lab(AmplituhedronParams(args.n, args.k, 2), seed=args.seed)
    Z = lab.external_data()
    if args.matrix is None and args.file is None:
        Y = lab.point(lab.positive_matrix(), Z)
    else:
        Y = read_matrix(args)
    value = lab.canonical_function(Y, Z)
    payload = {
        "k": args.k,
        "n": args.n,
        "form": value.form,
        "value": value.value,
        "status": value.provenance.status.value,
    }
    lines = [
        f"canonical function of A({args.n}, {args.k}, 2): {value.value}",
        f"status: {value.provenance.status.value} ({value.provenance.method})",
    ]
    emit(args, payload, lines)
    return EXIT_OK
