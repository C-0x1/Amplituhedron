"""``amplituhedron ai``: questions, cell explanations, models, budget and the MCP server.

Examples
--------
::

    amplituhedron ai ask "how many cells does Gr(2, 5) have?"
    amplituhedron ai explain-cell "3,4,5,6" --json
    amplituhedron ai models
    amplituhedron ai budget
    amplituhedron ai mcp        # serves the Model Context Protocol on standard input and output

Without a configured API key the commands use the offline mock provider, and each answer says so.
Keys are read from the environment and are never printed. ``ai mcp`` speaks JSON-RPC on standard
input and output, so it has no ``--json`` option.
"""

from __future__ import annotations

import argparse
from typing import Any

from amplituhedron.cli._parsing import EXIT_OK, add_json, command, emit, parse_rows

__all__ = ["register", "run"]

__features__ = ("AI64",)

_MOCK_NOTE = "No API key is configured, so the offline mock provider answered. Set one to use a real model."


def register(subparsers: Any) -> None:
    """Attach the ``ai`` command with its five actions."""
    parser = subparsers.add_parser("ai", help="ask questions, explain cells, list models and budgets")
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)

    ask = actions.add_parser("ask", help="answer a question with the laboratory's graded tools")
    ask.add_argument("question", help="the question in plain words")
    ask.add_argument("--max-steps", type=int, default=8, help="most model requests in the agent loop")
    add_json(ask)

    explain = actions.add_parser("explain-cell", help="explain a positroid cell from its affine window")
    explain.add_argument("window", help='the window f(1),...,f(n), e.g. "3,4,5,6"')
    add_json(explain)

    models = actions.add_parser("models", help="the models of the configured provider")
    add_json(models)

    budget = actions.add_parser("budget", help="the configured spending limits for a new session")
    add_json(budget)

    actions.add_parser("mcp", help="serve the laboratory tools over MCP on standard input and output")

    parser.set_defaults(func=run)


@command
def run(args: argparse.Namespace) -> int:
    """Run the action selected on the command line."""
    if args.action == "mcp":
        from amplituhedron.ai.mcp_server import main as serve

        return serve()
    if args.action == "ask":
        return _ask(args)
    if args.action == "explain-cell":
        return _explain_cell(args)
    if args.action == "models":
        return _models(args)
    return _budget(args)


def _provider() -> str:
    """The configured provider name, ``mock`` when no key is set."""
    from amplituhedron.ai.config import load_ai_config

    return load_ai_config().provider


def _answer(args: argparse.Namespace, result: Any) -> int:
    """Print an AI result: the payload with ``--json``, otherwise its Markdown with a provider note."""
    lines = result.to_markdown().splitlines()
    if _provider() == "mock":
        lines = [_MOCK_NOTE, "", *lines]
    emit(args, result.to_dict(), lines)
    return EXIT_OK


def _ask(args: argparse.Namespace) -> int:
    from amplituhedron.ai.ask import ask_laboratory

    result = ask_laboratory(args.question, max_steps=args.max_steps)
    return _answer(args, result)


def _explain_cell(args: argparse.Namespace) -> int:
    from amplituhedron.ai.explain_objects import explain_cell

    rows = parse_rows(args.window, "window")
    if len(rows) != 1 or any(value.denominator != 1 for value in rows[0]):
        raise ValueError('the window must be one list of integers, such as "3,4,5,6"')
    result = explain_cell([int(value) for value in rows[0]])
    return _answer(args, result)


def _models(args: argparse.Namespace) -> int:
    from amplituhedron.ai.client import get_client
    from amplituhedron.ai.models import model_table

    rows = model_table(get_client())
    lines = [" ".join(f"{key}={value}" for key, value in row.items()) for row in rows] or ["no models listed"]
    emit(args, {"provider": _provider(), "models": rows}, lines)
    return EXIT_OK


def _budget(args: argparse.Namespace) -> int:
    from amplituhedron.ai.config import load_ai_config
    from amplituhedron.ai.usage import UsageTracker

    settings = load_ai_config()
    tracker = UsageTracker(budget_tokens=settings.budget_tokens, budget_usd=settings.budget_usd)
    payload = {
        "provider": settings.provider,
        "budget_tokens": settings.budget_tokens,
        "budget_usd": settings.budget_usd,
        "remaining": tracker.remaining(),
        "spent": "nothing yet in a new session",
    }
    lines = [
        f"provider {settings.provider}",
        f"token budget {settings.budget_tokens if settings.budget_tokens is not None else 'not set'}",
        f"dollar budget {settings.budget_usd if settings.budget_usd is not None else 'not set'}",
    ]
    emit(args, payload, lines)
    return EXIT_OK
