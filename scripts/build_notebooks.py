"""Build the notebooks: convert each Jupytext source to .ipynb and execute it.

Every ``notebooks/src/NN_*.py`` (Jupytext percent format) becomes ``notebooks/NN_*.ipynb``. The notebook is
executed with the ``python3`` kernel in the ``notebooks/`` directory, with ``AMPLITUHEDRON_STATIC=1`` and
``MPLBACKEND=Agg``, so that widgets fall back to static output and the result does not depend on a display.
Volatile metadata (timestamps, kernel details) is removed so that rebuilt notebooks diff cleanly.

Examples
--------
::

    python scripts/build_notebooks.py             # build and execute every notebook
    python scripts/build_notebooks.py --only 03   # one notebook
    python scripts/build_notebooks.py --check     # execute in memory, write nothing
    python scripts/build_notebooks.py --no-execute
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
SOURCES = NOTEBOOKS / "src"
TIMEOUT = 300
_NAME = re.compile(r"^(\d\d)_[a-z0-9_]+\.py$")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def source_files(only: str | None = None) -> list[Path]:
    """The notebook sources in order; with ``only``, the one whose number is ``only``."""
    files = sorted(path for path in SOURCES.glob("*.py") if _NAME.match(path.name))
    if only is not None:
        wanted = f"{int(only):02d}"
        files = [path for path in files if path.name.startswith(wanted + "_")]
    return files


def target_of(path: Path) -> Path:
    """The .ipynb file generated from a source file."""
    return NOTEBOOKS / (path.stem + ".ipynb")


def convert(path: Path) -> Any:
    """Read a Jupytext percent script as a notebook with clean, stable metadata."""
    import jupytext

    nb = jupytext.read(path, fmt="py:percent")
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for index, cell in enumerate(nb.cells):
        cell.metadata = {}
        cell["id"] = f"cell-{index:03d}"
    return nb


def clean(nb: Any) -> Any:
    """Remove volatile metadata: execution timestamps, kernel versions and transient output data."""
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for cell in nb.cells:
        cell.metadata = {}
        for output in cell.get("outputs", []):
            if "metadata" in output:
                output["metadata"] = {}
            output.pop("transient", None)
    return nb


def execute(nb: Any, path: Path) -> Any:
    """Execute a notebook in ``notebooks/``; raise ``RuntimeError`` naming the notebook and the cell."""
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    environment = {"AMPLITUHEDRON_STATIC": "1", "MPLBACKEND": "Agg"}
    saved = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    client = NotebookClient(
        nb, timeout=TIMEOUT, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS)}}
    )
    try:
        client.execute()
    except CellExecutionError as error:
        index, summary = -1, "error"
        for i, cell in enumerate(nb.cells):
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    index = i
                    summary = f"{output.get('ename', 'Error')}: {output.get('evalue', '')}".rstrip(": ")
                    frames = [_ANSI.sub("", line) for line in output.get("traceback", [])]
                    arrows = [
                        line.strip() for frame in frames for line in frame.splitlines() if "-> " in line
                    ]
                    if arrows:
                        summary += f" (at {arrows[-1].split('-> ', 1)[-1].strip()})"
        raise RuntimeError(f"{path.name}: cell {index} failed: {summary}") from error
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return clean(nb)


def main(argv: list[str] | None = None) -> int:
    """Build the notebooks; return the process exit status."""
    parser = argparse.ArgumentParser(description="Convert and execute the notebooks.")
    parser.add_argument("--only", metavar="NN", help="build only the notebook with this number")
    parser.add_argument("--check", action="store_true", help="execute in memory and write nothing")
    parser.add_argument("--no-execute", action="store_true", help="convert without executing")
    args = parser.parse_args(argv)

    files = source_files(args.only)
    if not files:
        print("notebooks: no sources to build" + (f" for --only {args.only}" if args.only else ""))
        return 0
    import nbformat

    for path in files:
        nb = convert(path)
        if not args.no_execute:
            try:
                nb = execute(nb, path)
            except RuntimeError as error:
                print(f"FAILED {error}", file=sys.stderr)
                return 1
        if args.check:
            print(f"ok      {path.name}")
            continue
        nbformat.write(nb, target_of(path))
        print(f"wrote   {target_of(path).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
