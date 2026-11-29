"""A machine-readable description of the laboratory, and the ``llms.txt`` index for language models.

:func:`capability_manifest` collects in one dictionary what a program or a language model needs to
use the package: the version, every feature of the catalogue with its status, every tool with its
JSON Schema and status label, the commands of the command-line interface and, when the optional
server is installed, the routes of the REST interface. Everything is read from the package as it is,
so the manifest cannot drift from the code.

:func:`write_llms_txt` writes the same information as a short Markdown index in the ``llms.txt``
layout: a title, a one-paragraph summary, and sections with the install commands, the entry points,
the tools, the conventions and links to the documentation pages.

Examples
--------
>>> manifest = capability_manifest()
>>> manifest["name"], len(manifest["tools"]) >= 20
('amplituhedron', True)
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

from amplituhedron import __version__
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mcp_server import SUPPORTED
from amplituhedron.ai.toolkit import registered_tools
from amplituhedron.core.features import feature_status, package_root
from amplituhedron.core.serialization import dumps
from amplituhedron.core.status import Status

__all__ = ["SUMMARY", "capability_manifest", "llms_text", "write_llms_txt", "write_manifest"]
__features__ = ("AI62",)

SUMMARY = (
    "A Python laboratory for positive geometry: positive Grassmannians, positroid cells, amplituhedra,"
    " canonical forms and scattering amplitudes, with exact arithmetic, reproducible experiments and an"
    " optional assistant layer. Every result carries a status label that says how it was obtained."
)
"""The one-paragraph description used by the manifest and by ``llms.txt``."""

_MCP_COMMAND = "python -m amplituhedron.ai.mcp_server"
_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "patch", "head", "options"})

_CONVENTIONS = (
    "Column labels and particle labels are 1-based integers, as in the literature.",
    "A k-subset is a sorted tuple of labels, for example `(1, 3, 4)`.",
    "Exact numbers are `fractions.Fraction`; a tool argument is an integer or a string such as"
    ' `"3/7"`. A matrix is a list of rows.',
    "A positroid cell is a bounded affine permutation f with i <= f(i) <= i + n, given by its values"
    " f(1), ..., f(n); loops have f(i) = i and coloops f(i) = i + n.",
    "The external data Z is an n x (k + m) matrix with positive ordered maximal minors, and Y = C Z"
    " is a k x (k + m) matrix.",
    "A result is a `Result` with `.value` and `.status`; combined results take the weakest status of"
    " their inputs.",
    "Evidence is not proof: a numeric or conjectural result is supported by finite checks only.",
    "Plots of objects in more than three dimensions are projections and do not show everything.",
)

_STATUS_MEANING = {
    Status.THEOREM: "a published theorem applies, and its reference is attached",
    Status.EXACT: "computed in exact arithmetic",
    Status.CERTIFIED: "numerical, with a rigorous enclosure that proves the stated property",
    Status.NUMERIC: "floating-point or multi-precision evaluation with a stated tolerance",
    Status.EXPERIMENTAL: "an algorithm whose mathematical scope is still being established",
    Status.CONJECTURAL: "supported by evidence but not proved",
    Status.AI_UNVERIFIED: "assistant text that no computation or citation confirmed",
}

_LABEL_MEANING = {
    Label.VERIFIED: "every number in the text was returned by a laboratory tool during the same exchange",
    Label.CITED: "backed by entries of the catalogues of the laboratory, not by a computation",
    Label.UNVERIFIED: "model output that was not checked",
    Label.SPECULATIVE: "a suggestion that is meant to be tested",
}


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _tools() -> list[dict[str, Any]]:
    entries = []
    for name, entry in registered_tools().items():
        spec = entry.spec()
        entries.append(
            {
                "name": name,
                "description": _one_line(spec.description),
                "inputSchema": spec.parameters,
                "status": entry.status.value,
            }
        )
    return entries


def _walk_commands(parser: argparse.ArgumentParser, prefix: str) -> list[dict[str, str]]:
    commands: list[dict[str, str]] = []
    for action in parser._actions:
        choices = action.choices
        if not isinstance(choices, dict) or not all(
            isinstance(sub, argparse.ArgumentParser) for sub in choices.values()
        ):
            continue
        helps = {item.dest: item.help or "" for item in getattr(action, "_choices_actions", [])}
        for name in sorted(choices):
            full = f"{prefix} {name}"
            commands.append({"command": full, "help": _one_line(helps.get(name, ""))})
            commands.extend(_walk_commands(choices[name], full))
    return commands


def _cli_commands() -> list[dict[str, str]]:
    from amplituhedron.cli.app import build_parser

    return _walk_commands(build_parser(), "amplituhedron")


def _rest_routes() -> list[dict[str, Any]]:
    """The routes of the REST interface, or an empty list when the optional server is not available.

    Routes are read from the application and from its OpenAPI schema: recent versions of the web framework
    resolve the routes of included routers lazily, so they appear only in the schema.
    """
    try:
        app = importlib.import_module("amplituhedron.server.app").create_app()
    except ImportError:
        return []
    found: dict[str, set[str]] = {}
    for route in app.routes:
        path = getattr(route, "path", None)
        if isinstance(path, str):
            found.setdefault(path, set()).update(getattr(route, "methods", None) or [])
    schema = getattr(app, "openapi", None)
    if callable(schema):
        for path, operations in schema().get("paths", {}).items():
            methods = {name.upper() for name in operations if name.lower() in _HTTP_METHODS}
            found.setdefault(path, set()).update(methods)
    return [{"path": path, "methods": sorted(found[path])} for path in sorted(found)]


def _subpackages() -> list[dict[str, str]]:
    found = []
    for init in sorted(package_root().glob("*/__init__.py")):
        name = init.parent.name
        if name.startswith("_") or name == "data":
            continue
        lines = init.read_text(encoding="utf-8").strip().splitlines()
        summary = lines[0].strip().strip('"').strip() if lines else ""
        found.append({"name": f"amplituhedron.{name}", "summary": summary})
    return found


def capability_manifest() -> dict[str, Any]:
    """Describe the installed package: version, features, tools, commands and routes.

    Returns
    -------
    dict
        JSON-compatible, with the keys ``name``, ``version``, ``summary``, ``packages``,
        ``features`` (every catalogue entry with ``status`` ``implemented`` or ``planned``),
        ``tools`` (``name``, ``description``, ``inputSchema`` and ``status``), ``cli`` (every
        command with its help line), ``rest`` (routes, empty without the optional server),
        ``mcp`` (how to start the tool server and the protocol revisions it accepts),
        ``status_labels`` and ``answer_labels``.

    Examples
    --------
    >>> manifest = capability_manifest()
    >>> sorted(manifest["status_labels"])[:2]
    ['ai-unverified', 'certified']
    >>> {tool["name"] for tool in manifest["tools"]} >= {"count_cells", "membership"}
    True
    """
    return {
        "name": "amplituhedron",
        "version": __version__,
        "summary": SUMMARY,
        "packages": _subpackages(),
        "features": feature_status(),
        "tools": _tools(),
        "cli": _cli_commands(),
        "rest": _rest_routes(),
        "mcp": {"transport": "stdio", "command": _MCP_COMMAND, "protocol_versions": list(SUPPORTED)},
        "status_labels": {status.value: _STATUS_MEANING[status] for status in Status},
        "answer_labels": {label.value: _LABEL_MEANING[label] for label in Label},
    }


def _signature(tool: dict[str, Any]) -> str:
    properties = tool["inputSchema"].get("properties", {})
    required = set(tool["inputSchema"].get("required", []))
    arguments = [name if name in required else f"{name}=..." for name in properties]
    return f"{tool['name']}({', '.join(arguments)})"


def _docs_pages(root: Path) -> list[tuple[str, str]]:
    """Titles and repository-relative paths of the documentation pages under ``root / "docs"``."""
    docs = root / "docs"
    if not docs.is_dir():
        return []
    sections = sorted(docs.glob("[0-9]*/*.md"), key=lambda p: (p.parent.name, p.name != "index.md", p.name))
    files = [docs / "index.md", *sections]
    pages = []
    for path in files:
        if not path.is_file():
            continue
        heading = next(
            (line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# ")), ""
        )
        title = heading[2:].strip() or path.stem
        pages.append((title, path.relative_to(root).as_posix()))
    return pages


def llms_text(root: str | Path | None = None) -> str:
    """The text of ``llms.txt``: a concise Markdown index of the package for language models.

    Parameters
    ----------
    root
        The repository root. When it holds a ``docs`` directory, the documentation section links to
        its pages; otherwise that section only says where the documentation is.

    Examples
    --------
    >>> text = llms_text()
    >>> text.startswith("# Amplituhedron"), "## Tools" in text, "`count_cells(k, n)`" in text
    (True, True, True)
    """
    manifest = capability_manifest()
    lines = [
        "# Amplituhedron",
        "",
        f"> {SUMMARY}",
        "",
        f"Version {manifest['version']}. Python 3.11 or newer. MIT license. This file is generated by"
        " `amplituhedron.ai.manifest.write_llms_txt`; the same information is available as JSON from"
        " `amplituhedron.ai.manifest.capability_manifest()`.",
        "",
        "## Install",
        "",
        '- `pip install -e .` in a clone of the repository installs the core; `pip install -e ".[all]"`'
        " adds the notebooks, the optional machine-learning helpers, the REST server, the test tools"
        " and the documentation tools.",
        "- Extras: `jupyter`, `ml`, `accel`, `exact`, `viz3d`, `server`, `dev`, `docs`, `all`. Without"
        " its extra, an optional function raises an error that names the extra to install.",
        "- Check the installation with `amplituhedron --version`.",
        "",
        "## Entry points",
        "",
        "- `import amplituhedron`: the Python package. Sub-packages:",
    ]
    lines += [f"  - `{package['name']}`: {package['summary']}" for package in manifest["packages"]]
    lines += [
        "- `amplituhedron.ai.toolkit.call_tool(name, arguments)`: run one of the tools below from Python;"
        " it returns a dictionary with `ok`, `result`, `status` and `tool`, and it does not raise.",
        f"- `{_MCP_COMMAND}`: a Model Context Protocol server on standard input and output (one JSON-RPC"
        " 2.0 message per line) that offers the same tools.",
        "- `amplituhedron`: the command-line interface. Commands:",
    ]
    lines += [
        f"  - `{command['command']}`" + (f": {command['help']}" if command["help"] else "")
        for command in manifest["cli"]
    ]
    lines += ["", "## Tools", ""]
    lines += [
        f"- `{_signature(tool)}`: {tool['description']} Status: {tool['status']}."
        for tool in manifest["tools"]
    ]
    lines += ["", "## Conventions", ""]
    lines += [f"- {item}" for item in _CONVENTIONS]
    lines += ["", "## Status labels", ""]
    lines += [f"- `{name}`: {meaning}." for name, meaning in manifest["status_labels"].items()]
    lines += [
        "",
        "Answers of the optional assistant carry one of these labels: "
        + "; ".join(f"`{name}` ({meaning})" for name, meaning in manifest["answer_labels"].items())
        + ". Assistant text is model output and is unverified unless its label says otherwise.",
        "",
        "## Documentation",
        "",
    ]
    base = None if root is None else Path(root)
    pages = _docs_pages(base) if base is not None else []
    if pages:
        lines += [f"- [{title}]({path})" for title, path in pages]
    else:
        lines.append("- The documentation is in the `docs` directory of the repository.")
    if base is not None and (base / "README.md").is_file():
        lines.append("- [README](README.md)")
    lines.append(
        "- API reference: every public module, class and function has a docstring;"
        " `help(amplituhedron.<package>.<module>)` shows it."
    )
    return "\n".join(lines) + "\n"


def write_llms_txt(path: str | Path) -> Path:
    """Write ``llms.txt`` to ``path`` and return the path; the directory of ``path`` is the root.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     write_llms_txt(Path(folder) / "llms.txt").read_text(encoding="utf-8").splitlines()[0]
    '# Amplituhedron'
    """
    target = Path(path)
    target.write_text(llms_text(target.resolve().parent), encoding="utf-8")
    return target


def write_manifest(path: str | Path) -> Path:
    """Write :func:`capability_manifest` as JSON to ``path`` and return the path."""
    target = Path(path)
    target.write_text(dumps(capability_manifest(), indent=2) + "\n", encoding="utf-8")
    return target
