"""Conjecture notebook: statuses, falsifiers, evidence, persistence and rendering."""

from __future__ import annotations

import json

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.conjectures import CONJECTURE_STATUSES, Conjecture, ConjectureNotebook


@pytest.fixture
def notebook(tmp_path):
    return ConjectureNotebook(tmp_path / "conjectures.json")


def test_falsifier_refuted_at_n_equal_one(notebook):
    conj = notebook.add(
        "Cells of Gr(1, n) number 2**n",
        parameters={"n": (1, 6)},
        falsifier="cells(1, n) == 2 ** n",
    )
    found = notebook.test(conj.id, trials=20, seed=0)
    assert found["mode"] == "exhaustive"
    assert found["counterexample"]["point"] == {"n": 1}
    assert notebook.get(conj.id).status == "refuted"


def test_refuted_markdown_says_evidence_is_not_proof(notebook):
    conj = notebook.add("Cells of Gr(1, n) number 2**n", {"n": (1, 3)}, "cells(1, n) == 2 ** n")
    notebook.test(conj.id)
    markdown = notebook.to_markdown()
    assert "evidence is not proof" in markdown
    assert "counterexample" in markdown.lower()


def test_every_status_renders_the_evidence_note(notebook):
    open_one = notebook.add("open statement")
    supported = notebook.add("supported statement", {"n": (1, 3)}, "cells(1, n) == 2 ** n - 1")
    notebook.test(supported.id)
    proved = notebook.add("proved statement")
    notebook.mark_proved(proved.id, "Postnikov2006")
    markdown = notebook.to_markdown()
    assert markdown.count("evidence is not proof") == 3
    assert notebook.get(open_one.id).status == "open"
    assert notebook.get(supported.id).status == "supported"
    assert "Postnikov" in markdown


def test_mark_proved_with_unknown_key_raises(notebook):
    conj = notebook.add("some statement")
    with pytest.raises(ValidationError):
        notebook.mark_proved(conj.id, "NoSuchReference2099")
    assert notebook.get(conj.id).status == "open"


def test_mark_proved_then_refute_is_refused(notebook):
    conj = notebook.add("some statement")
    notebook.mark_proved(conj.id, "Postnikov2006")
    with pytest.raises(ValidationError):
        notebook.refute(conj.id, {"n": 1})


def test_refuted_cannot_be_marked_proved(notebook):
    conj = notebook.add("some statement", {"n": (1, 2)}, "cells(1, n) == 2 ** n")
    notebook.test(conj.id)
    with pytest.raises(ValidationError):
        notebook.mark_proved(conj.id, "Postnikov2006")


def test_passing_test_moves_open_to_supported_but_never_to_theorem(notebook):
    conj = notebook.add("cells of Gr(1, n) number 2**n - 1", {"n": (1, 6)}, "cells(1, n) == 2 ** n - 1")
    result = notebook.test(conj.id, trials=20)
    assert result["counterexample"] is None
    assert result["checked"] == 6
    assert notebook.get(conj.id).status == "supported"
    assert "theorem" not in CONJECTURE_STATUSES


def test_status_theorem_is_rejected_on_construction():
    with pytest.raises(ValidationError):
        Conjecture(id="C001", statement="x", status="theorem")


def test_test_without_falsifier_raises(notebook):
    conj = notebook.add("no falsifier here")
    with pytest.raises(ValidationError):
        notebook.test(conj.id)


def test_large_grid_is_sampled_with_the_seed(notebook):
    conj = notebook.add("cells(1, n) == 2 ** n - 1", {"n": (1, 6)}, "cells(1, n) == 2 ** n - 1")
    first = notebook.test(conj.id, trials=4, seed=7)
    assert first["mode"] == "random"
    assert first["checked"] == 4
    assert first["counterexample"] is None
    assert notebook.get(conj.id).status == "supported"


def test_falsifier_names_need_ranges(notebook):
    with pytest.raises(ValidationError):
        notebook.add("bad", {"m": (1, 3)}, "n + 1 > 0")


def test_add_evidence_and_refute_record_entries(notebook):
    conj = notebook.add("statement")
    notebook.add_evidence(conj.id, "hand check for n = 2", "consistent", record_id="abc123")
    assert notebook.get(conj.id).evidence[0]["record_id"] == "abc123"
    notebook.refute(conj.id, {"n": 2})
    assert notebook.get(conj.id).status == "refuted"
    with pytest.raises(ValidationError):
        notebook.refute(conj.id, {})


def test_empty_statement_and_description_are_refused(notebook):
    with pytest.raises(ValidationError):
        notebook.add("   ")
    conj = notebook.add("statement")
    with pytest.raises(ValidationError):
        notebook.add_evidence(conj.id, "", "consistent")


def test_unknown_id_raises(notebook):
    with pytest.raises(ValidationError):
        notebook.get("C999")


def test_persistence_round_trip(tmp_path):
    path = tmp_path / "nested" / "conjectures.json"
    first = ConjectureNotebook(path)
    conj = first.add("cells(1, n) == 2 ** n", {"n": (1, 4)}, "cells(1, n) == 2 ** n")
    first.test(conj.id)
    second = ConjectureNotebook(path)
    assert len(second) == 1
    loaded = second.get(conj.id)
    assert loaded.status == "refuted"
    assert loaded.parameters == {"n": (1, 4)}
    assert loaded.evidence[-1]["outcome"] == "counterexample"
    assert "conjectures" in json.loads(path.read_text(encoding="utf-8"))


def test_loading_a_file_with_status_theorem_is_refused(tmp_path):
    path = tmp_path / "bad.json"
    record = {
        "id": "C001",
        "statement": "x",
        "parameters": {},
        "evidence": [],
        "status": "theorem",
        "created": "",
        "falsifier": None,
    }
    path.write_text(json.dumps({"format": 1, "conjectures": [record]}), encoding="utf-8")
    with pytest.raises(ValidationError):
        ConjectureNotebook(path)


def test_loading_wrong_format_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"format": 9}), encoding="utf-8")
    with pytest.raises(ValidationError):
        ConjectureNotebook(path)


def test_loading_duplicate_ids_is_refused(tmp_path):
    path = tmp_path / "dup.json"
    record = {
        "id": "C001",
        "statement": "x",
        "parameters": {},
        "evidence": [],
        "status": "open",
        "created": "",
        "falsifier": None,
    }
    path.write_text(json.dumps({"format": 1, "conjectures": [record, record]}), encoding="utf-8")
    with pytest.raises(ValidationError):
        ConjectureNotebook(path)


def test_malformed_record_is_refused():
    with pytest.raises(ValidationError):
        Conjecture.from_dict({"id": "C001"})


def test_parameter_validation(notebook):
    with pytest.raises(ValidationError):
        notebook.add("x", {"n": (3, 1)})
    with pytest.raises(ValidationError):
        notebook.add("x", {"n": (1.0, 3)})
    with pytest.raises(ValidationError):
        notebook.add("x", {"n": (1, 2, 3)})
    with pytest.raises(ValidationError):
        notebook.add("x", {"not valid": (1, 2)})


def test_membership_length_and_iteration(notebook):
    conj = notebook.add("statement")
    assert conj.id in notebook
    assert "C999" not in notebook
    assert [item.id for item in notebook] == [conj.id]
    assert conj.id == "C001"


def test_markdown_lists_parameters_falsifier_and_evidence(notebook):
    conj = notebook.add("cells(1, n) == 2 ** n - 1", {"n": (1, 3)}, "cells(1, n) == 2 ** n - 1")
    notebook.add_evidence(conj.id, "hand check", "consistent")
    notebook.test(conj.id)
    markdown = notebook.to_markdown()
    assert "n in [1, 3]" in markdown
    assert "`cells(1, n) == 2 ** n - 1`" in markdown
    assert "exhaustive check" in markdown
    assert markdown.startswith("# Conjectures")
