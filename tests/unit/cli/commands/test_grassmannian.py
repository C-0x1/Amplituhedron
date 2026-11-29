"""Tests of the ``grassmannian`` command: minors, classification and sampling."""

from __future__ import annotations

import json

import pytest

from amplituhedron.cli.app import main


def test_classify_prints_totally_positive(capsys):
    assert main(["grassmannian", "classify", "--matrix", "1,0,-1,-2;0,1,3,4"]) == 0
    assert capsys.readouterr().out == "totally-positive\n"


def test_mixed_sign_minors_are_not_positive(capsys):
    assert main(["grassmannian", "classify", "--matrix", "1,0,0,0,0;0,1,-1,0,0"]) == 0
    assert capsys.readouterr().out == "not-positive\n"


def test_all_minors_of_one_sign_are_totally_nonnegative(capsys):
    # The subspace has no orientation: flipping the sign of one row flips every minor, same point.
    assert main(["grassmannian", "classify", "--matrix", "1,0,0,0,0;0,-1,0,0,0"]) == 0
    assert capsys.readouterr().out == "totally-nonnegative\n"


def test_malformed_matrix_exits_with_two_and_explains_on_stderr(capsys):
    assert main(["grassmannian", "classify", "--matrix", "1,0;x,1"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not a number" in captured.err


def test_ragged_matrix_is_rejected(capsys):
    assert main(["grassmannian", "classify", "--matrix", "1,0,0;0,1"]) == 2
    assert "same number of entries" in capsys.readouterr().err


def test_shape_options_must_match_the_matrix(capsys):
    assert main(["grassmannian", "classify", "--matrix", "1,0,-1,-2;0,1,3,4", "--k", "3"]) == 2
    assert "rows" in capsys.readouterr().err


def test_minors_json_keys_are_the_index_sets(capsys):
    assert main(["grassmannian", "minors", "--matrix", "1,0,-1,-2;0,1,3,4", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["k"] == 2 and payload["n"] == 4
    assert payload["minors"]["1,2"] == {"$frac": "1/1"}
    assert payload["minors"]["1,3"] == {"$frac": "3/1"}


def test_sample_is_reproducible_from_the_seed(capsys):
    assert main(["grassmannian", "sample", "--k", "2", "--n", "5", "--seed", "7", "--json"]) == 0
    first = capsys.readouterr().out
    assert main(["grassmannian", "sample", "--k", "2", "--n", "5", "--seed", "7", "--json"]) == 0
    assert capsys.readouterr().out == first
    payload = json.loads(first)
    assert payload["method"] == "cauchy" and payload["seed"] == 7
    assert len(payload["matrix"]) == 2 and len(payload["matrix"][0]) == 5


def test_matrix_can_come_from_a_json_file(tmp_path, capsys):
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[1, 0, -1, -2], [0, 1, 3, 4]]), encoding="utf-8")
    assert main(["grassmannian", "classify", "--file", str(path)]) == 0
    assert capsys.readouterr().out == "totally-positive\n"


def test_matrix_and_file_together_are_rejected(tmp_path, capsys):
    path = tmp_path / "point.json"
    path.write_text("[[1, 0], [0, 1]]", encoding="utf-8")
    assert main(["grassmannian", "classify", "--matrix", "1,0;0,1", "--file", str(path)]) == 2
    assert "not both" in capsys.readouterr().err


def test_help_lists_every_action(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["grassmannian", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for action in ("minors", "classify", "sample"):
        assert action in text
