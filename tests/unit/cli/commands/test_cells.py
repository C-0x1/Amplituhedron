"""Tests of the ``cells`` command: counting, listing and describing positroid cells."""

from __future__ import annotations

import json

import pytest

from amplituhedron.cli.app import main


def test_count_json_for_gr_2_4(capsys):
    assert main(["cells", "count", "--k", "2", "--n", "4", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"count": 33}


def test_list_prints_one_window_per_cell(capsys):
    assert main(["cells", "list", "--k", "2", "--n", "4"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 33
    assert lines[0] == "3, 4, 5, 6"


def test_info_describes_the_top_cell(capsys):
    assert main(["cells", "info", "--k", "2", "--n", "4", "--cell", "3,4,5,6", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["window"] == [3, 4, 5, 6]
    assert payload["dimension"] == 4
    assert payload["length"] == 0
    assert payload["loops"] == [] and payload["coloops"] == []


def test_info_rejects_a_cell_of_another_grassmannian(capsys):
    assert main(["cells", "info", "--k", "2", "--n", "5", "--cell", "3,4,5,6"]) == 2
    assert "Gr(2, 4)" in capsys.readouterr().err


def test_info_rejects_a_non_integer_window(capsys):
    assert main(["cells", "info", "--k", "2", "--n", "4", "--cell", "3,4.5,5,6"]) == 2
    assert "integers" in capsys.readouterr().err


def test_help_lists_every_action(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["cells", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for action in ("count", "list", "info"):
        assert action in text
