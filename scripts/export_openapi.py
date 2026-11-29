"""Write the OpenAPI document of the REST API to ``sdk/openapi.json``.

The file is written with sorted keys and a trailing newline so that it diffs cleanly.
With ``--check`` nothing is written: the script exits 1 when the committed file is out of date.

Examples
--------
::

    python scripts/export_openapi.py          # rewrite sdk/openapi.json
    python scripts/export_openapi.py --check  # fail when sdk/openapi.json is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "sdk" / "openapi.json"


def render() -> str:
    """The OpenAPI document of the application as canonical JSON text."""
    sys.path.insert(0, str(ROOT / "src"))
    from amplituhedron.server.app import create_app

    document = create_app().openapi()
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write or check the document; return the process exit status."""
    parser = argparse.ArgumentParser(description="Export the OpenAPI document of the REST API.")
    parser.add_argument("--check", action="store_true", help="fail if the committed file is out of date")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET.relative_to(ROOT)} is out of date; run python scripts/export_openapi.py")
            return 1
        print(f"{TARGET.relative_to(ROOT)} is up to date")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
