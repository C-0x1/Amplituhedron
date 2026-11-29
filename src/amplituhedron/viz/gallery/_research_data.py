"""Private data for the research and assistant figures: real runs of the registry, sweeps and interfaces.

Everything here is produced by calling the library: experiments are run into an in-memory registry,
conjectures go through a notebook in a temporary directory, and the assistant uses the offline mock.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import amplituhedron
from amplituhedron.ai.ask import ask_laboratory
from amplituhedron.ai.config import PROVIDERS
from amplituhedron.ai.manifest import capability_manifest
from amplituhedron.ai.mock import mock_client, text_reply, tool_call_reply
from amplituhedron.ai.toolkit import call_tool, registered_tools
from amplituhedron.cli.app import main as cli_main
from amplituhedron.core.errors import AmplituhedronError
from amplituhedron.core.features import feature_status
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.experiments.sweeps import grid, run_sweep, sweep_table
from amplituhedron.research.conjectures import CONJECTURE_STATUSES, Conjecture, ConjectureNotebook
from amplituhedron.sdk.lab import Lab

__all__: list[str] = []

QUESTION = "How many cells does the positive Grassmannian Gr(2, 5) have?"
REPOSITORY = Path(amplituhedron.__file__).resolve().parents[2]


def registry_runs() -> list[dict[str, Any]]:
    """Eleven experiments run into a registry: task, label, start in seconds after the first, duration."""
    plans = [("cell_census", {"k": k, "n": n}, f"Gr({k}, {n})") for k, n in ((2, 5), (2, 6), (3, 6), (2, 7))]
    plans += [
        ("sample_positivity", {"k": k, "n": n, "count": 20}, f"{k} × {n}")
        for k, n in ((2, 6), (3, 6), (3, 7), (4, 8))
    ]
    plans += [("form_independence", {"n": n, "points": 2}, f"n = {n}") for n in (5, 6, 7)]
    with ExperimentRegistry() as registry:
        for task, parameters, _ in plans:
            registry.add(ExperimentRunner(ExperimentConfig(f"{task} run", task, parameters, seed=2026)).run())
        records = sorted(registry.latest(len(plans)), key=lambda record: record.started or "")
    first = datetime.fromisoformat(records[0].started or "")
    labels = {(task, json.dumps(parameters, sort_keys=True)): label for task, parameters, label in plans}
    rows = []
    for record in records:
        key = (record.config.task, json.dumps(dict(record.config.parameters), sort_keys=True))
        start = (datetime.fromisoformat(record.started or "") - first).total_seconds()
        rows.append(
            {
                "task": record.config.task,
                "label": labels[key],
                "start": start,
                "duration": float(record.duration),
                "status": record.status,
                "id": record.id,
            }
        )
    return rows


@lru_cache(maxsize=1)
def census_sweep() -> dict[str, Any]:
    """A sweep of the cell census over a grid of ``(k, n)``: the totals as a table."""
    ks, ns = (1, 2, 3), (4, 5, 6, 7, 8)
    base = ExperimentConfig("census", "cell_census", {"k": 1, "n": 4}, seed=7)
    table = sweep_table(run_sweep(base, grid(k=list(ks), n=list(ns))), ["k", "n", "total", "status"])
    totals = {(row["k"], row["n"]): int(row["total"]) for row in table}
    return {"ks": ks, "ns": ns, "totals": totals, "done": sum(row["status"] == "done" for row in table)}


def conjecture_cases() -> dict[str, Any]:
    """Three conjectures taken through a notebook, and what the notebook refuses to do."""
    with tempfile.TemporaryDirectory() as folder:
        notebook = ConjectureNotebook(Path(folder) / "conjectures.json")
        plans = (
            ("cells of Gr(1, n) number 2ⁿ − 1", {"n": (1, 8)}, "cells(1, n) == 2**n - 1", "Postnikov2006"),
            (
                "cells of Gr(2, n): c(n) = 5 c(n − 1) − 2",
                {"n": (4, 7)},
                "cells(2, n) == 5 * cells(2, n - 1) - 2",
                None,
            ),
            ("cells(2, n) > cells(1, n) for n ≥ 4", {"n": (4, 8)}, "cells(2, n) > cells(1, n)", None),
        )
        rows = []
        refuted_id = None
        for statement, parameters, falsifier, reference in plans:
            conjecture = notebook.add(statement, parameters=parameters, falsifier=falsifier)
            path = [conjecture.status]
            outcome = notebook.test(conjecture.id)
            path.append(outcome["status"])
            if reference and outcome["status"] == "supported":
                path.append(notebook.mark_proved(conjecture.id, reference).status)
            if outcome["status"] == "refuted":
                refuted_id = conjecture.id
            point = outcome["counterexample"]["point"] if outcome["counterexample"] else None
            rows.append({"statement": statement, "path": path, "checked": outcome["checked"], "point": point})
        refusals = {"prove a refuted conjecture": False, "status 'theorem'": False}
        try:
            notebook.mark_proved(refuted_id or "", "Postnikov2006")
        except AmplituhedronError:
            refusals["prove a refuted conjecture"] = True
        try:
            Conjecture(id="X", statement="x", parameters={}, status="theorem")
        except (AmplituhedronError, TypeError, ValueError):
            refusals["status 'theorem'"] = True
    return {"statuses": CONJECTURE_STATUSES, "rows": rows, "refused": refusals}


@lru_cache(maxsize=1)
def assistant_layers() -> dict[str, Any]:
    """Counts that describe the assistant layer: providers, wire formats, tools, labels, features."""
    manifest = capability_manifest()
    tools = Counter(entry.function.__module__.rsplit(".", 1)[-1] for entry in registered_tools().values())
    features = [feature for feature in feature_status() if feature["kind"] == "ai"]
    categories = Counter(feature["category"] for feature in features)
    return {
        "providers": {name: spec.wires for name, spec in PROVIDERS.items()},
        "tools": dict(sorted(tools.items())),
        "labels": list(manifest["answer_labels"]),
        "categories": dict(sorted(categories.items())),
        "implemented": sum(feature["status"] == "implemented" for feature in features),
        "features": len(features),
    }


def assistant_bands() -> tuple[tuple[str, list[tuple[str, str]]], ...]:
    """The five bands of the assistant diagram, from providers to features: (band, [(tile, detail)])."""
    layers = assistant_layers()
    wires = {name: " or ".join(kinds) for name, kinds in layers["providers"].items()}
    client = [
        ("messages", "one format for all"),
        ("retry and fallback", "a bounded number of attempts"),
        ("cache", "keyed by request"),
        ("usage budget", "tokens and cost"),
    ]
    return (
        ("Providers", [(name, f"wire: {wires[name]}") for name in layers["providers"]]),
        ("Client", client),
        ("Tools", [(name.replace("_", " "), f"{count} tools") for name, count in layers["tools"].items()]),
        ("Guardrails", [(name, "answer label") for name in layers["labels"]]),
        ("Features", [(name.split(" · ")[1], f"{n} features") for name, n in layers["categories"].items()]),
    )


def guardrail_examples() -> list[dict[str, Any]]:
    """The same question answered by three scripted mock conversations, with the label each receives."""
    scripts = (
        (
            "calls the tool and reports its result",
            [
                tool_call_reply("count_cells", {"k": 2, "n": 5}),
                text_reply("Gr(2, 5) has 131 positroid cells."),
            ],
        ),
        (
            "calls the tool and reports another number",
            [
                tool_call_reply("count_cells", {"k": 2, "n": 5}),
                text_reply("Gr(2, 5) has 140 positroid cells."),
            ],
        ),
        ("answers from memory, correctly", [text_reply("Gr(2, 5) has 131 positroid cells.")]),
    )
    rows = []
    for behaviour, script in scripts:
        answer = ask_laboratory(QUESTION, client=mock_client(script=script))
        rows.append(
            {
                "behaviour": behaviour,
                "text": answer.text,
                "label": answer.label.value,
                "warnings": list(answer.warnings),
                "tools": [event.get("name") for event in answer.evidence if event.get("name")],
            }
        )
    return rows


@lru_cache(maxsize=1)
def interface_answers() -> list[dict[str, Any]]:
    """The number of cells of Gr(2, 5) asked through every interface, with the size of each interface."""
    manifest = capability_manifest()
    lab = Lab(AmplituhedronParams(n=5, k=2, m=2))
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        cli_main(["cells", "count", "--k", "2", "--n", "5", "--json"])
    tool = call_tool("count_cells", {"k": 2, "n": 5})
    commands = [entry["command"] for entry in manifest["cli"]]
    leaves = [name for name in commands if not any(other.startswith(name + " ") for other in commands)]
    rest = [
        route for route in manifest["rest"] if route["path"] == "/health" or route["path"].startswith("/v1/")
    ]
    rows = [
        {
            "name": "Python SDK",
            "size": f"{len([name for name in dir(Lab) if not name.startswith('_')])} methods of Lab",
            "call": "len(Lab(params).cells())",
            "answer": len(lab.cells()),
        },
        {
            "name": "Command line",
            "size": f"{len(leaves)} commands",
            "call": "amplituhedron cells count --k 2 --n 5",
            "answer": json.loads(output.getvalue())["count"],
        },
        {
            "name": "REST",
            "size": f"{len(rest)} routes",
            "call": "GET /v1/cells/count?k=2&n=5",
            "answer": _rest_answer(),
            "otherwise": "the server extra is not installed",
        },
        {
            "name": "MCP tool server",
            "size": f"{len(manifest['tools'])} tools",
            "call": "tools/call count_cells {k: 2, n: 5}",
            "answer": tool["result"],
        },
        {
            "name": "JavaScript",
            "size": _javascript_size(),
            "call": "client.countCells(2, 5)",
            "answer": None,
            "otherwise": "calls the REST route",
        },
    ]
    return rows


def _rest_answer() -> int | None:
    """The answer of the REST route through the in-process test client, or None without the server extra."""
    try:
        from fastapi.testclient import TestClient

        from amplituhedron.server.app import create_app
    except ImportError:
        return None
    response = TestClient(create_app()).get("/v1/cells/count", params={"k": 2, "n": 5})
    return int(response.json()["result"]["count"])


def _javascript_size() -> str:
    """The number of methods declared by the JavaScript client, read from its type declarations."""
    declarations = REPOSITORY / "sdk" / "js" / "index.d.ts"
    if not declarations.is_file():
        return "client in sdk/js"
    names = set(re.findall(r"^\s+(\w+)\(", declarations.read_text(encoding="utf-8"), flags=re.MULTILINE))
    return f"{len(names - {'constructor'})} methods"
