"""Tests of the ``tree`` command: the amplituhedron map and membership."""

from __future__ import annotations

import json

import pytest

from amplituhedron.cli.app import main

CONFIG = "1,0,-1,-2,-3;0,1,3,4,5"
IMAGE = "-5,-20,-70,-254;13,39,129,453"


def test_map_gives_the_image_of_a_positive_matrix(capsys):
    assert main(["tree", "map", "--k", "2", "--n", "5", "--m", "2", "--matrix", CONFIG, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["point"] == [
        [{"$frac": "-5/1"}, {"$frac": "-20/1"}, {"$frac": "-70/1"}, {"$frac": "-254/1"}],
        [{"$frac": "13/1"}, {"$frac": "39/1"}, {"$frac": "129/1"}, {"$frac": "453/1"}],
    ]


def test_map_text_output_prints_the_rows(capsys):
    assert main(["tree", "map", "--k", "2", "--n", "5", "--m", "2", "--matrix", CONFIG]) == 0
    assert capsys.readouterr().out.splitlines() == ["-5, -20, -70, -254", "13, 39, 129, 453"]


def test_membership_of_an_image_is_inside_with_status_theorem(capsys):
    args = ["tree", "membership", "--k", "2", "--n", "5", "--m", "2", "--matrix=" + IMAGE]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "inside the amplituhedron" in text
    assert "status: theorem" in text


def test_membership_of_a_reversed_point_is_outside(capsys):
    args = [
        "tree",
        "membership",
        "--k",
        "2",
        "--n",
        "5",
        "--m",
        "2",
        "--matrix=-254,-70,-20,-5;453,129,39,13",
    ]
    assert main([*args, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["inside"] is False
    assert payload["provenance"]["status"] == "theorem"


def test_map_rejects_a_matrix_that_is_not_totally_nonnegative(capsys):
    assert main(["tree", "map", "--k", "2", "--n", "5", "--m", "2", "--matrix", "1,0,0,0,0;0,1,-1,0,0"]) == 2
    assert capsys.readouterr().err.startswith("amplituhedron: error:")


def test_shape_of_the_external_data_is_checked(capsys):
    args = ["tree", "map", "--k", "2", "--n", "5", "--m", "2", "--matrix", CONFIG, "--data", "1,2;3,4"]
    assert main(args) == 2
    assert "5 x 4" in capsys.readouterr().err


def test_help_lists_both_actions(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["tree", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert "map" in text and "membership" in text
