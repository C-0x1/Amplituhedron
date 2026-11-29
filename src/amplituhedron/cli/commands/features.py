"""``amplituhedron features``: show the feature catalogue and what is implemented."""

from __future__ import annotations

import argparse
import json
from typing import Any

from amplituhedron.core.features import feature_status

__all__ = ["register", "run"]


def run(args: argparse.Namespace) -> int:
    """Print the feature table (or JSON with ``--json``)."""
    rows = feature_status()
    if args.kind:
        rows = [r for r in rows if r["kind"] == args.kind]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    done = sum(1 for r in rows if r["status"] == "implemented")
    for r in rows:
        mark = "x" if r["status"] == "implemented" else " "
        print(f"[{mark}] {r['id']:<5} {r['title']}")
    print(f"{done}/{len(rows)} implemented")
    return 0


def register(subparsers: Any) -> None:
    """Attach the ``features`` sub-command."""
    parser = subparsers.add_parser("features", help="list catalogue features and their status")
    parser.add_argument("--kind", choices=["core", "research", "ai"], help="filter by feature kind")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.set_defaults(func=run)
