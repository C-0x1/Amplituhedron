"""Feature catalogue and automatic implementation tracking.

The catalogue (``data/features.json``) lists every planned capability.  A module claims a
feature by declaring ``__features__ = ("R02",)`` at module level; the status of every feature
is derived from the source tree, so dashboards and documentation can never drift.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from amplituhedron._autoload import scan_literal

__all__ = ["Feature", "feature_status", "implemented_features", "load_catalog", "package_root"]


@dataclass(frozen=True)
class Feature:
    """One catalogue entry.

    Parameters
    ----------
    id
        Stable identifier such as ``"C1"``, ``"R17"`` or ``"AI05"``.
    kind
        ``"core"``, ``"research"`` or ``"ai"``.
    category
        Human-readable group name.
    title
        Short feature title.
    """

    id: str
    kind: str
    category: str
    title: str


def package_root() -> Path:
    """Return the directory of the installed ``amplituhedron`` package."""
    return Path(__file__).resolve().parent.parent


@cache
def load_catalog() -> tuple[Feature, ...]:
    """Load the feature catalogue shipped with the package.

    Examples
    --------
    >>> ids = [f.id for f in load_catalog()]
    >>> "C1" in ids and len(ids) == len(set(ids))
    True
    """
    raw = json.loads((package_root() / "data" / "features.json").read_text(encoding="utf-8"))
    return tuple(Feature(**item) for item in raw)


def implemented_features() -> dict[str, list[str]]:
    """Map feature id to the dotted names of the modules that declare it in ``__features__``."""
    root = package_root()
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        module = "amplituhedron." + ".".join(path.relative_to(root).with_suffix("").parts)
        for feature_id in scan_literal(path, "__features__"):
            found.setdefault(feature_id, []).append(module)
    return found


def feature_status() -> list[dict[str, object]]:
    """Return one row per catalogue feature with its implementation status.

    Examples
    --------
    >>> rows = feature_status()
    >>> {r["status"] for r in rows} <= {"implemented", "planned"}
    True
    """
    done = implemented_features()
    return [
        {
            "id": f.id,
            "kind": f.kind,
            "category": f.category,
            "title": f.title,
            "status": "implemented" if f.id in done else "planned",
            "modules": done.get(f.id, []),
        }
        for f in load_catalog()
    ]
