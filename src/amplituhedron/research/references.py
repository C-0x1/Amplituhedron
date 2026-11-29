"""The bibliographic database: verified references, looked up, searched, cross-checked and validated.

The data file is shipped unchanged from the verified bibliography.  Entries are never invented here;
:func:`validate_database` checks the structure of the file and reports every problem it finds.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from amplituhedron.core.errors import ValidationError

__all__ = [
    "Reference",
    "all_cited_keys",
    "get_reference",
    "load_references",
    "references_for_module",
    "search_references",
    "uncited_keys",
    "validate_database",
]
__features__ = ("R46",)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIN_YEAR, MAX_YEAR = 1950, 2026
_ARXIV = re.compile(r"^(\d{4}\.\d{4,5}|[a-z][a-z\-]*(\.[A-Za-z][A-Za-z\-]*)?/\d{7})(v\d+)?$")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_CITATION = re.compile(r"\[([A-Za-z][A-Za-z0-9]*)\]")


@dataclass(frozen=True)
class Reference:
    """One bibliographic entry.

    Parameters
    ----------
    key
        Unique citation key, for example ``"Postnikov2006"``.
    authors
        Author names as they appear in the source.
    title, venue
        Title, and journal or preprint series.
    year
        Publication year.
    arxiv, doi
        arXiv identifier and DOI, or ``None``.
    tags
        Free topic tags.

    Examples
    --------
    >>> get_reference("Postnikov2006").arxiv
    'math/0609764'
    """

    key: str
    authors: tuple[str, ...]
    title: str
    year: int
    venue: str
    arxiv: str | None
    doi: str | None
    tags: tuple[str, ...]


def _read(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _entries() -> tuple[Reference, ...]:
    return tuple(
        Reference(
            key=item["key"],
            authors=tuple(item["authors"]),
            title=item["title"],
            year=int(item["year"]),
            venue=item["venue"],
            arxiv=item.get("arxiv"),
            doi=item.get("doi"),
            tags=tuple(item.get("tags", ())),
        )
        for item in _read("references.json")
    )


def load_references() -> tuple[Reference, ...]:
    """Every reference of the database, in file order.

    Examples
    --------
    >>> len(load_references()) >= 50
    True
    """
    return _entries()


def get_reference(key: str) -> Reference:
    """The reference with the given key.

    Raises
    ------
    ValidationError
        If no reference has that key.

    Examples
    --------
    >>> get_reference("Gale1963").year
    1963
    """
    for ref in _entries():
        if ref.key == key:
            return ref
    raise ValidationError(f"no reference with key {key!r}")


def search_references(
    text: str | None = None,
    tag: str | None = None,
    author: str | None = None,
    year: int | None = None,
) -> list[Reference]:
    """References matching every given criterion.

    ``text`` is a case-insensitive substring of the key, title or venue; ``tag`` must equal one of the
    tags exactly; ``author`` is a case-insensitive substring of an author name; ``year`` is exact.

    Examples
    --------
    >>> [ref.key for ref in search_references(tag="m=2")][:1]
    ['ArkaniHamedThomasTrnka2018']
    """
    found = []
    needle = text.lower() if text is not None else None
    surname = author.lower() if author is not None else None
    for ref in _entries():
        if needle is not None and needle not in f"{ref.key} {ref.title} {ref.venue}".lower():
            continue
        if tag is not None and tag not in ref.tags:
            continue
        if surname is not None and not any(surname in name.lower() for name in ref.authors):
            continue
        if year is not None and ref.year != year:
            continue
        found.append(ref)
    return found


def _known() -> set[str]:
    return {ref.key for ref in _entries()}


def _cited_in(source: str) -> set[str]:
    try:
        docstrings = [ast.get_docstring(node, clean=False) or "" for node in _docstring_nodes(source)]
    except SyntaxError:
        return set()
    return {key for text in docstrings for key in _CITATION.findall(text) if key in _known()}


_DocNode = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _docstring_nodes(source: str) -> list[_DocNode]:
    tree = ast.parse(source)
    nodes: list[_DocNode] = [tree]
    nodes += [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    ]
    return nodes


def references_for_module(module_name: str) -> list[str]:
    """Keys cited in square brackets in the docstrings of one module, in order of appearance.

    Raises
    ------
    ValidationError
        If the module cannot be found.

    Examples
    --------
    >>> "Postnikov2006" in references_for_module("amplituhedron.positroids.enumeration")
    True
    """
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        raise ValidationError(f"module {module_name!r} cannot be found")
    source = Path(spec.origin).read_text(encoding="utf-8")
    ordered: list[str] = []
    for node in _docstring_nodes(source):
        for key in _CITATION.findall(ast.get_docstring(node, clean=False) or ""):
            if key in _known() and key not in ordered:
                ordered.append(key)
    return ordered


def _package_sources() -> list[Path]:
    root = Path(__file__).resolve().parent.parent
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _theorem_references() -> set[str]:
    return {key for item in _read("theorems.json") for key in item["references"]}


def all_cited_keys() -> set[str]:
    """Keys cited in the docstrings of the package or referenced by a theorem statement."""
    cited = set(_theorem_references())
    for path in _package_sources():
        cited |= _cited_in(path.read_text(encoding="utf-8"))
    return cited


def uncited_keys() -> list[str]:
    """Keys of the database that nothing in the package cites, sorted."""
    return sorted(_known() - all_cited_keys())


def validate_database() -> list[str]:
    """Structural problems of the reference data; an empty list means the database is valid.

    Checks unique keys, key syntax, that each entry has authors, a title and a venue, that arXiv
    identifiers and DOIs have the standard shapes, and that years lie between 1950 and 2026.

    Examples
    --------
    >>> validate_database()
    []
    """
    problems: list[str] = []
    seen: set[str] = set()
    for item in _read("references.json"):
        key = item.get("key", "<missing key>")
        if key in seen:
            problems.append(f"duplicate key {key!r}")
        seen.add(key)
        if not isinstance(key, str) or not _KEY.match(key):
            problems.append(f"key {key!r} is not a plain identifier")
        if not item.get("authors"):
            problems.append(f"{key}: no authors")
        if not str(item.get("title", "")).strip():
            problems.append(f"{key}: no title")
        if not str(item.get("venue", "")).strip():
            problems.append(f"{key}: no venue")
        year = item.get("year")
        if not isinstance(year, int) or not MIN_YEAR <= year <= MAX_YEAR:
            problems.append(f"{key}: year {year!r} is outside {MIN_YEAR}-{MAX_YEAR}")
        arxiv = item.get("arxiv")
        if arxiv is not None and not _ARXIV.match(str(arxiv)):
            problems.append(f"{key}: arXiv identifier {arxiv!r} has the wrong shape")
        doi = item.get("doi")
        if doi is not None and not _DOI.match(str(doi)):
            problems.append(f"{key}: DOI {doi!r} has the wrong shape")
    return problems
