#!/usr/bin/env python3
"""Run exactly the checks that continuous integration runs.

Usage: python scripts/check.py [lint|types|tests|docs|notebooks|package|js|all|full] [-- extra pytest args]
``all`` = lint + types + tests + docs + js;  ``full`` = all + notebooks + package.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "MPLBACKEND": "Agg", "AMPLITUHEDRON_STATIC": "1", "PYTHONHASHSEED": "0"}


def run(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=REPO, env=ENV)
    if result.returncode != 0:
        sys.exit(result.returncode)


def lint() -> None:
    run("ruff", "check", ".")
    run("ruff", "format", "--check", ".")


def types() -> None:
    run(sys.executable, "-m", "mypy")


def tests(extra: list[str]) -> None:
    run(
        sys.executable,
        "-m",
        "pytest",
        "--cov=amplituhedron",
        "--cov-report=term:skip-covered",
        "--cov-fail-under=80",
        *extra,
    )


def docs() -> None:
    run(sys.executable, "-m", "sphinx", "-W", "--keep-going", "-q", "-b", "html", "docs", "docs/_build/html")


def notebooks() -> None:
    builder = REPO / "scripts" / "build_notebooks.py"
    if not builder.is_file() or not any((REPO / "notebooks" / "src").glob("*.py")):
        print("notebooks: nothing to execute yet")
        return
    run(sys.executable, str(builder), "--check")


def package() -> None:
    shutil.rmtree(REPO / "dist", ignore_errors=True)
    run(sys.executable, "-m", "build")
    run(sys.executable, "-m", "twine", "check", *[str(p) for p in sorted((REPO / "dist").iterdir())])


def js() -> None:
    sdk = REPO / "sdk" / "js"
    node = shutil.which("node")
    if not sdk.is_dir() or node is None:
        print("js: SDK not present yet (or node unavailable)")
        return
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    major = version.lstrip("v").split(".")[0]
    if not major.isdigit() or int(major) < 20:
        print(f"js: skipped, the SDK tests need Node 20 or newer (found {version or 'an unknown version'})")
        return
    run("node", "--test", str(sdk / "test"))


def main() -> None:
    args = sys.argv[1:]
    extra = args[args.index("--") + 1 :] if "--" in args else []
    target = args[0] if args and args[0] != "--" else "all"
    steps = {
        "lint": [lint],
        "types": [types],
        "tests": [lambda: tests(extra)],
        "docs": [docs],
        "notebooks": [notebooks],
        "package": [package],
        "js": [js],
        "all": [lint, types, lambda: tests(extra), docs, js],
        "full": [lint, types, lambda: tests(extra), docs, js, notebooks, package],
    }
    if target not in steps:
        sys.exit(__doc__)
    for step in steps[target]:
        step()
    print(f"check '{target}': OK")


if __name__ == "__main__":
    main()
