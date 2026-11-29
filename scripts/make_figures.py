"""Render the gallery figures into ``docs/_static/figures`` and keep their manifest up to date.

Every figure is a registered function of ``amplituhedron.viz.gallery``. The manifest lists, for each
figure, its file, size, title, caption and alternative text; the documentation and the README are built
from it. Rendering a subset merges its entries into the existing manifest by figure id, so the entries
of the other modules are kept.

Examples
--------
::

    python scripts/make_figures.py                      # every figure
    python scripts/make_figures.py --only g01_overview  # the figures of one gallery module
    python scripts/make_figures.py --list               # the registered figures, without rendering
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "_static" / "figures"


def chosen_ids(prefix: str | None) -> list[str]:
    """Ids of the registered figures whose gallery module name starts with ``prefix`` (all without one)."""
    from amplituhedron.viz.figures import registered_figures

    registry = registered_figures()
    if prefix is None:
        return sorted(registry)
    return sorted(id for id, spec in registry.items() if spec.module.rsplit(".", 1)[-1].startswith(prefix))


def merge_manifest(previous: list[dict], entries: list[dict]) -> list[dict]:
    """The manifest with ``entries`` replacing or extending ``previous``, sorted by module and id."""
    merged = {entry["id"]: entry for entry in previous}
    merged.update({entry["id"]: entry for entry in entries})
    return sorted(merged.values(), key=lambda entry: (entry["module"], entry["id"]))


def main(argv: list[str] | None = None) -> int:
    """Render the chosen figures; return the process exit status."""
    parser = argparse.ArgumentParser(description="Render the gallery figures.")
    parser.add_argument(
        "--only", metavar="MODULE_PREFIX", help="render only gallery modules with this prefix"
    )
    parser.add_argument("--list", action="store_true", help="list the figures without rendering them")
    parser.add_argument("--out", type=Path, default=TARGET, help="output directory")
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(ROOT / "src"))
    from amplituhedron.viz.figures import render_all

    ids = chosen_ids(args.only)
    if not ids:
        print(f"no gallery figures match {args.only!r}" if args.only else "no gallery figures are registered")
        return 1 if args.only else 0
    if args.list:
        for name in ids:
            print(name)
        return 0
    manifest = args.out / "manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
    entries = render_all(args.out, only=ids)
    merged = merge_manifest(previous, entries)
    manifest.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for entry in entries:
        target = args.out / entry["file"]
        shown = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
        print(f"wrote   {shown}  {entry['width']} x {entry['height']}")
    print(f"manifest: {len(merged)} figure(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
