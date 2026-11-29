"""``amplituhedron grassmannian``: minors, positivity and sampling of Gr(k, n).

Examples
--------
Classify a matrix::

    amplituhedron grassmannian classify --matrix "1,0,-1,-2;0,1,3,4"

Sample a random totally non-negative point of Gr(2, 5) reproducibly::

    amplituhedron grassmannian sample --k 2 --n 5 --seed 7 --json
"""

from __future__ import annotations

import argparse
from typing import Any

from amplituhedron.cli._parsing import (
    EXIT_OK,
    add_json,
    add_matrix_options,
    check_shape,
    command,
    emit,
    format_rows,
    read_matrix,
)
from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.positivity import positivity_report
from amplituhedron.grassmannian.sampling import sample_positive

__all__ = ["register", "run"]


def register(subparsers: Any) -> None:
    """Attach the ``grassmannian`` command with its three actions."""
    parser = subparsers.add_parser("grassmannian", help="maximal minors, positivity and sampling of Gr(k, n)")
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)

    minors = actions.add_parser("minors", help="the maximal minors of a matrix")
    add_matrix_options(minors)
    minors.add_argument("--k", type=int, default=None, help="check the number of rows")
    minors.add_argument("--n", type=int, default=None, help="check the number of columns")

    classify = actions.add_parser("classify", help="totally positive, totally nonnegative or neither")
    add_matrix_options(classify)
    classify.add_argument("--k", type=int, default=None, help="check the number of rows")
    classify.add_argument("--n", type=int, default=None, help="check the number of columns")

    sample = actions.add_parser("sample", help="a random totally nonnegative point of Gr(k, n)")
    sample.add_argument("--k", type=int, required=True, help="rank k")
    sample.add_argument("--n", type=int, required=True, help="number of columns n")
    sample.add_argument("--seed", type=int, default=None, help="seed; the configured seed when omitted")
    add_json(sample)

    parser.set_defaults(func=run)


@command
def run(args: argparse.Namespace) -> int:
    """Run the action selected on the command line."""
    if args.action == "sample":
        return _sample(args)
    rows = read_matrix(args)
    check_shape(rows, args.k, args.n)
    if args.action == "minors":
        return _minors(args, rows)
    return _classify(args, rows)


def _minors(args: argparse.Namespace, rows: Any) -> int:
    minors = maximal_minors(rows)
    payload = {
        "k": len(rows),
        "n": len(rows[0]),
        "minors": {",".join(map(str, I)): v for I, v in minors.items()},
    }
    lines = [f"{','.join(map(str, I))}: {value}" for I, value in minors.items()]
    emit(args, payload, lines)
    return EXIT_OK


def _classify(args: argparse.Namespace, rows: Any) -> int:
    report = positivity_report(rows)
    classification = str(report.value["classification"])
    payload = {"classification": classification, "k": len(rows), "n": len(rows[0])}
    emit(args, payload, [classification])
    return EXIT_OK


def _sample(args: argparse.Namespace) -> int:
    if args.k < 1 or args.n < args.k:
        raise ValidationError("sample needs 1 <= k <= n")
    seed = get_config().seed if args.seed is None else args.seed
    point = sample_positive(args.k, args.n, "cauchy", seed)
    payload = {"k": args.k, "n": args.n, "method": point.method, "seed": seed, "matrix": point.matrix}
    emit(args, payload, format_rows(point.matrix))
    return EXIT_OK
