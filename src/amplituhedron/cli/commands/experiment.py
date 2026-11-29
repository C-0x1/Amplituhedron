"""``amplituhedron experiment``: run registered tasks, and list, show and reproduce stored runs.

Examples
--------
::

    amplituhedron experiment run --task cell_census --param k=2 --param n=5
    amplituhedron experiment list --limit 5
    amplituhedron experiment show RUN_ID
    amplituhedron experiment reproduce RUN_ID

Parameters are given as ``key=value``; values are read as JSON when they parse, otherwise as text.
``reproduce`` exits with 0 when the outputs agree and with 1 when they do not.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from amplituhedron.cli._parsing import EXIT_CHECK_FAILED, EXIT_OK, add_json, command, emit
from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import to_jsonable
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.reproducibility import compare_records, reproduce
from amplituhedron.experiments.runner import ExperimentRunner

__all__ = ["register", "run"]


def register(subparsers: Any) -> None:
    """Attach the ``experiment`` command with its four actions."""
    parser = subparsers.add_parser("experiment", help="run, list, show and reproduce recorded experiments")
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)

    run_parser = actions.add_parser("run", help="run a registered task and store its record")
    run_parser.add_argument("--task", required=True, help="name of a registered task")
    run_parser.add_argument("--name", default=None, help="label of the run; the task name by default")
    run_parser.add_argument("--param", action="append", default=[], help="a task parameter as key=value")
    run_parser.add_argument("--seed", type=int, default=None, help="seed; the configured seed by default")
    run_parser.add_argument("--precision", type=int, default=None, help="working precision in digits")
    _registry_option(run_parser)
    add_json(run_parser)

    listing = actions.add_parser("list", help="list stored runs, newest first")
    listing.add_argument("--limit", type=int, default=10, help="how many runs to list")
    _registry_option(listing)
    add_json(listing)

    show = actions.add_parser("show", help="the stored record of one run")
    show.add_argument("id", help="the run identifier")
    _registry_option(show)
    add_json(show)

    again = actions.add_parser("reproduce", help="run a stored configuration again and compare")
    again.add_argument("id", help="the run identifier")
    _registry_option(again)
    add_json(again)

    parser.set_defaults(func=run)


def _registry_option(parser: argparse.ArgumentParser) -> None:
    """The ``--registry`` option: a database file other than the configured default."""
    parser.add_argument(
        "--registry", default=None, help="path of the registry file (default: data directory)"
    )


def _parameters(items: list[str]) -> dict[str, Any]:
    """Turn ``key=value`` strings into a dictionary; values are JSON when they parse."""
    parameters: dict[str, Any] = {}
    for item in items:
        key, separator, text = item.partition("=")
        if not separator or not key.strip():
            raise ValidationError(f"--param needs key=value, got {item!r}")
        try:
            parameters[key.strip()] = json.loads(text)
        except json.JSONDecodeError:
            parameters[key.strip()] = text
    return parameters


@command
def run(args: argparse.Namespace) -> int:
    """Run the action selected on the command line."""
    if args.action == "run":
        return _run(args)
    with ExperimentRegistry(args.registry) as registry:
        if args.action == "list":
            return _list(args, registry)
        if args.action == "show":
            return _show(args, registry)
        return _reproduce(args, registry)


def _run(args: argparse.Namespace) -> int:
    settings = get_config()
    config = ExperimentConfig(
        name=args.name or args.task,
        task=args.task,
        parameters=_parameters(args.param),
        seed=settings.seed if args.seed is None else args.seed,
        precision_digits=settings.precision_digits if args.precision is None else args.precision,
    ).validate()
    record = ExperimentRunner(config).run()
    with ExperimentRegistry(args.registry) as registry:
        identifier = registry.add(record)
    payload = {"id": identifier, "task": args.task, "status": record.status, "outputs": record.outputs}
    lines = [f"run {identifier}: {record.status}"]
    lines += [f"{key} = {json.dumps(to_jsonable(value))}" for key, value in record.outputs.items()]
    emit(args, payload, lines)
    return EXIT_OK if record.status == "done" else EXIT_CHECK_FAILED


def _list(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    records = registry.latest(args.limit)
    rows = [{"id": r.id, "task": r.config.task, "status": r.status} for r in records]
    lines = [f"{row['id']}  {row['status']:<8} {row['task']}" for row in rows] or ["no stored runs"]
    emit(args, {"runs": rows}, lines)
    return EXIT_OK


def _show(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    record = registry.get(args.id)
    text = json.dumps(to_jsonable(record.to_dict()), indent=2, sort_keys=True).splitlines()
    emit(args, record.to_dict(), text)
    return EXIT_OK


def _reproduce(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    original = registry.get(args.id)
    again = reproduce(original)
    agree = bool(compare_records(original, again)["outputs_equal"])
    verdict = "outputs agree with the stored run" if agree else "outputs differ from the stored run"
    emit(args, {"id": args.id, "outputs_equal": agree}, [verdict])
    return EXIT_OK if agree else EXIT_CHECK_FAILED
