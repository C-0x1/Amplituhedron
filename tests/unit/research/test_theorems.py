"""The theorem catalogue: allowed kinds and statuses, references, conjectures and implementation links."""

from __future__ import annotations

import json

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research import theorems
from amplituhedron.research.references import DATA_DIR, get_reference
from amplituhedron.research.theorems import (
    KINDS,
    STATUSES,
    check_implemented_by,
    get_statement,
    load_statements,
    statements_for,
    status_summary,
    validate_statements,
)


def test_catalogue_is_valid_and_loads():
    assert validate_statements() == []
    statements = load_statements()
    assert len(statements) == len(json.loads((DATA_DIR / "theorems.json").read_text(encoding="utf-8")))


def test_every_statement_references_existing_keys():
    for statement in load_statements():
        for key in statement.references:
            assert get_reference(key).key == key, (statement.id, key)


def test_kinds_and_statuses_are_from_the_allowed_sets():
    for statement in load_statements():
        assert statement.kind in KINDS, statement.id
        assert statement.status in STATUSES, statement.id


def test_conjectures_are_never_labelled_theorems():
    conjectures = [s for s in load_statements() if s.kind == "conjecture"]
    assert conjectures, "the catalogue should contain at least one conjecture"
    for statement in conjectures:
        assert statement.status == "conjecture", statement.id
    assert get_statement("conj.signflip-m4").status == "conjecture"


def test_statement_lookup_and_unknown_id():
    assert get_statement("thm.kermit").kind == "theorem"
    with pytest.raises(ValidationError, match="no statement with id"):
        get_statement("thm.does-not-exist")


def test_statements_for_matches_ids_names_and_references():
    assert [s.id for s in statements_for("kermit")] == ["thm.kermit"]
    assert "thm.gale" in [s.id for s in statements_for("Gale1963")]


def test_check_implemented_by_reports_every_name():
    report = check_implemented_by()
    assert report["total"] == len(report["resolved"]) + len(report["unresolved"])
    assert "amplituhedron.positroids.enumeration.enumerate_cells" in report["resolved"]


def test_missing_implementation_is_reported_not_raised(monkeypatch):
    fake = (
        theorems.Statement(
            id="thm.fake",
            kind="theorem",
            name="fake",
            statement="fake",
            conditions="",
            status="theorem",
            references=("Gale1963",),
            implemented_by=(
                "amplituhedron.no_such_package.func",
                "amplituhedron.positroids.enumeration.no_such_function",
                "amplituhedron.positroids.enumeration.enumerate_cells",
            ),
        ),
    )
    monkeypatch.setattr(theorems, "_statements", lambda: fake)
    report = check_implemented_by()
    assert report["resolved"] == ["amplituhedron.positroids.enumeration.enumerate_cells"]
    assert "amplituhedron.no_such_package.func" in report["unresolved"]
    assert "no_such_function" in report["unresolved"]["amplituhedron.positroids.enumeration.no_such_function"]


def test_malformed_catalogue_is_detected(monkeypatch):
    bad = [
        {"id": "x", "kind": "lemma", "status": "theorem", "references": ["Gale1963"]},
        {"id": "y", "kind": "conjecture", "status": "theorem", "references": ["Nobody1900"]},
        {"id": "x", "kind": "theorem", "status": "proved", "references": []},
    ]
    monkeypatch.setattr(theorems, "_raw", lambda: bad)
    problems = validate_statements()
    assert any("kind 'lemma'" in p for p in problems)
    assert any("must have status 'conjecture'" in p for p in problems)
    assert any("unknown reference 'Nobody1900'" in p for p in problems)
    assert "duplicate id 'x'" in problems
    assert any("status 'proved'" in p for p in problems)


def test_status_summary_counts_everything():
    summary = status_summary()
    assert summary["statements"] == len(load_statements())
    assert sum(summary["by_status"].values()) == summary["statements"]
    assert sum(summary["by_kind"].values()) == summary["statements"]
    assert summary["resolved_names"] <= summary["implemented_names"]
