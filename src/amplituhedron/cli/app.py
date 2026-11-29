"""Command-line entry point with automatic command discovery.

Every module in ``amplituhedron.cli.commands`` that defines ``register(subparsers)`` becomes a
sub-command; adding a file is all that is needed to add a command.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from pathlib import Path

from amplituhedron import __version__

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with every discovered sub-command registered."""
    parser = argparse.ArgumentParser(
        prog="amplituhedron", description="Amplituhedron computational laboratory"
    )
    parser.add_argument("--version", action="version", version=f"amplituhedron {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    commands_dir = Path(__file__).resolve().parent / "commands"
    for path in sorted(commands_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module = importlib.import_module(f"amplituhedron.cli.commands.{path.stem}")
        if hasattr(module, "register"):
            module.register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return the process exit code.

    Examples
    --------
    >>> main([])  # doctest: +ELLIPSIS
    usage: amplituhedron ...
    0
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    return int(func(args) or 0)
