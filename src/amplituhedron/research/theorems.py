"""The theorem catalogue: definitions, theorems, conjectures and identities, with their code links.

Every statement carries a kind and a status.  A conjecture is always labelled ``conjecture``, never
``theorem``.  The ``implemented_by`` entries name the code that realises a statement; a name whose module
does not exist yet is reported as unresolved, not as an error.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.references import DATA_DIR, get_reference

__all__ = [
    "KINDS",
    "STATUSES",
    "Statement",
    "check_implemented_by",
    "get_statement",
    "load_statements",
    "statements_for",
    "status_summary",
    "validate_statements",
]
__features__ = ()

KINDS = ("definition", "theorem", "conjecture", "identity", "algorithm")
STATUSES = ("theorem", "conjecture")


@dataclass(frozen=True)
class Statement:
    """One mathematical statement of the catalogue.

    Parameters
    ----------
    id
        Unique identifier, for example ``"thm.cells"``.
    kind
        One of :data:`KINDS`.
    name, statement, conditions
        Human-readable name, the statement itself, and its hypotheses.
    status
        One of :data:`STATUSES`; a conjecture is never ``theorem``.
    references
        Keys of the reference database.
    implemented_by
        Dotted names of the functions that realise the statement.

    Examples
    --------
    >>> get_statement("thm.cells").kind
    'theorem'
    """

    id: str
    kind: str
    name: str
    statement: str
    conditions: str
    status: str
    references: tuple[str, ...]
    implemented_by: tuple[str, ...]


def _raw() -> list[Mapping[str, Any]]:
    return json.loads((DATA_DIR / "theorems.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _statements() -> tuple[Statement, ...]:
    problems = _problems(_raw())
    if problems:
        raise ValidationError("the theorem catalogue is malformed: " + "; ".join(problems))
    return tuple(
        Statement(
            id=item["id"],
            kind=item["kind"],
            name=item["name"],
            statement=item["statement"],
            conditions=item["conditions"],
            status=item["status"],
            references=tuple(item["references"]),
            implemented_by=tuple(item["implemented_by"]),
        )
        for item in _raw()
    )


def _problems(items: list[Mapping[str, Any]]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for item in items:
        ident = str(item.get("id", "<missing id>"))
        if ident in seen:
            found.append(f"duplicate id {ident!r}")
        seen.add(ident)
        if item.get("kind") not in KINDS:
            found.append(f"{ident}: kind {item.get('kind')!r} is not one of {KINDS}")
        if item.get("status") not in STATUSES:
            found.append(f"{ident}: status {item.get('status')!r} is not one of {STATUSES}")
        if item.get("kind") == "conjecture" and item.get("status") != "conjecture":
            found.append(f"{ident}: a conjecture must have status 'conjecture'")
        for key in item.get("references", []):
            try:
                get_reference(key)
            except ValidationError:
                found.append(f"{ident}: unknown reference {key!r}")
    return found


def load_statements() -> tuple[Statement, ...]:
    """Every statement of the catalogue, in file order.

    Raises
    ------
    ValidationError
        If the catalogue has an unknown kind or status, a conjecture not labelled as one, or an unknown
        reference key.

    Examples
    --------
    >>> len(load_statements()) >= 20
    True
    """
    return _statements()


def get_statement(ident: str) -> Statement:
    """The statement with the given identifier.

    Raises
    ------
    ValidationError
        If there is no such statement.

    Examples
    --------
    >>> get_statement("conj.signflip-m4").status
    'conjecture'
    """
    for statement in _statements():
        if statement.id == ident:
            return statement
    raise ValidationError(f"no statement with id {ident!r}")


def statements_for(tag: str) -> list[Statement]:
    """Statements that mention ``tag`` in their id, kind, name, statement or references.

    The match is a case-insensitive substring test.

    Examples
    --------
    >>> [s.id for s in statements_for("kermit")]
    ['thm.kermit']
    """
    needle = tag.lower()
    found = []
    for s in _statements():
        haystack = " ".join([s.id, s.kind, s.name, s.statement, *s.references]).lower()
        if needle in haystack:
            found.append(s)
    return found


def validate_statements() -> list[str]:
    """Problems of the catalogue as found by the same rules as :func:`load_statements`; empty when valid.

    Examples
    --------
    >>> validate_statements()
    []
    """
    return _problems(_raw())


def _resolve(dotted: str) -> tuple[bool, str]:
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:cut])
        try:
            obj: Any = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name is not None and module_name.startswith(exc.name):
                continue
            return False, f"import failed: {exc}"
        except ImportError as exc:
            return False, f"import failed: {exc}"
        for attribute in parts[cut:]:
            if not hasattr(obj, attribute):
                return False, f"{attribute!r} is not an attribute of {module_name!r}"
            obj = getattr(obj, attribute)
        return True, "ok"
    return False, "module cannot be found"


def check_implemented_by() -> dict[str, Any]:
    """Resolve every ``implemented_by`` name; report the resolved names and the reasons for the others.

    Returns a dictionary with ``resolved`` (sorted list of names), ``unresolved`` (name to reason) and
    ``total``.  A missing module is reported, not raised.

    Examples
    --------
    >>> report = check_implemented_by()
    >>> report["total"] == len(report["resolved"]) + len(report["unresolved"])
    True
    """
    names = sorted({name for s in _statements() for name in s.implemented_by})
    resolved, unresolved = [], {}
    for name in names:
        ok, reason = _resolve(name)
        if ok:
            resolved.append(name)
        else:
            unresolved[name] = reason
    return {"resolved": resolved, "unresolved": unresolved, "total": len(names)}


def status_summary() -> dict[str, Any]:
    """Counts of statements by kind and by status, and how many names resolve to code.

    Examples
    --------
    >>> summary = status_summary()
    >>> summary["by_status"]["conjecture"] >= 1
    True
    """
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for s in _statements():
        by_kind[s.kind] = by_kind.get(s.kind, 0) + 1
        by_status[s.status] = by_status.get(s.status, 0) + 1
    code = check_implemented_by()
    return {
        "statements": len(_statements()),
        "by_kind": dict(sorted(by_kind.items())),
        "by_status": dict(sorted(by_status.items())),
        "implemented_names": code["total"],
        "resolved_names": len(code["resolved"]),
    }
