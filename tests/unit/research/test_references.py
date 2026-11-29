"""The reference database: validation, lookup, search, module citations and the bundled data."""

from __future__ import annotations

import json

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research import references as refs
from amplituhedron.research.references import (
    DATA_DIR,
    all_cited_keys,
    get_reference,
    load_references,
    references_for_module,
    search_references,
    uncited_keys,
    validate_database,
)


def test_database_is_valid():
    assert validate_database() == []


def test_lookup_returns_the_verified_entry():
    ref = get_reference("Postnikov2006")
    assert ref.arxiv == "math/0609764"
    assert ref.authors == ("A. Postnikov",) and ref.year == 2006
    assert "le-diagrams" in ref.tags


def test_unknown_key_is_refused():
    with pytest.raises(ValidationError, match="no reference with key"):
        get_reference("Nobody1900")


def test_search_by_tag_author_year_and_text():
    assert len(search_references(tag="m=2")) >= 2
    assert all("m=2" in ref.tags for ref in search_references(tag="m=2"))
    assert {ref.key for ref in search_references(author="postnikov")} >= {"Postnikov2006"}
    assert all(ref.year == 2006 for ref in search_references(year=2006))
    assert [ref.key for ref in search_references(text="Amplituhedron", year=2014)][:1] == [
        "ArkaniHamedTrnka2014"
    ]
    assert search_references(tag="no-such-tag") == []


def test_loaded_references_match_the_bundled_file():
    raw = json.loads((DATA_DIR / "references.json").read_text(encoding="utf-8"))
    loaded = load_references()
    assert [ref.key for ref in loaded] == [item["key"] for item in raw]
    assert len(loaded) == len({ref.key for ref in loaded})


def test_references_of_a_module_come_from_its_docstrings():
    cited = references_for_module("amplituhedron.positroids.enumeration")
    assert "Postnikov2006" in cited
    assert all(get_reference(key) for key in cited)
    with pytest.raises(ValidationError, match="cannot be found"):
        references_for_module("amplituhedron.no_such_module_here")


def test_cited_and_uncited_partition_the_database():
    cited = all_cited_keys()
    uncited = uncited_keys()
    everything = {ref.key for ref in load_references()}
    assert set(uncited) == everything - cited
    assert cited <= everything


def test_validation_reports_each_kind_of_problem(monkeypatch):
    broken = [
        {
            "key": "Twice2000",
            "authors": ["A. B"],
            "title": "T",
            "venue": "V",
            "year": 2000,
            "arxiv": None,
            "doi": None,
            "tags": [],
        },
        {
            "key": "Twice2000",
            "authors": ["A. B"],
            "title": "T",
            "venue": "V",
            "year": 2000,
            "arxiv": None,
            "doi": None,
            "tags": [],
        },
        {
            "key": "Old1900",
            "authors": ["A. B"],
            "title": "T",
            "venue": "V",
            "year": 1900,
            "arxiv": "not-an-id",
            "doi": "nonsense",
            "tags": [],
        },
        {
            "key": "Empty2001",
            "authors": [],
            "title": " ",
            "venue": "",
            "year": 2001,
            "arxiv": None,
            "doi": None,
            "tags": [],
        },
    ]
    monkeypatch.setattr(refs, "_read", lambda name: broken)
    problems = validate_database()
    assert "duplicate key 'Twice2000'" in problems
    assert any("year 1900" in p for p in problems)
    assert any("arXiv identifier 'not-an-id'" in p for p in problems)
    assert any("DOI 'nonsense'" in p for p in problems)
    assert "Empty2001: no authors" in problems and "Empty2001: no title" in problems
    assert "Empty2001: no venue" in problems


def test_arxiv_identifiers_of_both_shapes_are_accepted(monkeypatch):
    good = [
        {
            "key": "New2014",
            "authors": ["A. B"],
            "title": "T",
            "venue": "V",
            "year": 2014,
            "arxiv": "1312.2007",
            "doi": "10.4171/AIHPD/124",
            "tags": [],
        },
        {
            "key": "Old2009",
            "authors": ["A. B"],
            "title": "T",
            "venue": "V",
            "year": 2009,
            "arxiv": "hep-th/9711200",
            "doi": None,
            "tags": [],
        },
    ]
    monkeypatch.setattr(refs, "_read", lambda name: good)
    assert validate_database() == []
