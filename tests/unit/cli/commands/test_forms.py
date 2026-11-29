"""Tests of the ``forms`` command: the polygon canonical function and the m = 2 form."""

from __future__ import annotations

import json

import pytest

from amplituhedron.cli.app import main

SQUARE_CCW = "0,0;1,0;1,1;0,1"


def test_polygon_value_inside_the_parabola_polygon(capsys):
    args = ["forms", "polygon", "--points", "0,0;1,1;2,4;3,9;4,16", "--at", "2,5", "--json"]
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["form"] == "omega_k1"
    assert payload["value"] == {"$frac": "4/1"}
    assert payload["inside"] is True
    assert payload["status"] == "theorem"


def test_polygon_reports_a_point_outside(capsys):
    assert main(["forms", "polygon", "--points", SQUARE_CCW, "--at", "10,5"]) == 0
    text = capsys.readouterr().out
    assert "outside the polygon" in text
    assert "status: theorem" in text


def test_polygon_rejects_clockwise_vertices(capsys):
    assert main(["forms", "polygon", "--points", "0,0;0,1;1,1;1,0", "--at", "0.3,0.2"]) == 2
    assert "counter-clockwise" in capsys.readouterr().err


def test_polygon_rejects_points_that_are_not_planar(capsys):
    assert main(["forms", "polygon", "--points", "0,0,0;1,0,0;0,1,0", "--at", "0.3,0.2"]) == 2
    assert "two coordinates" in capsys.readouterr().err


def test_polygon_rejects_a_point_on_a_spurious_pole(capsys):
    assert main(["forms", "polygon", "--points", SQUARE_CCW, "--at", "0.5,0.5"]) == 2
    assert "spurious pole" in capsys.readouterr().err


def test_m2_default_point_is_a_theorem(capsys):
    assert main(["forms", "m2", "--k", "2", "--n", "5", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["form"] == "omega_m2"
    assert payload["status"] == "theorem"


def test_m2_value_at_a_given_point(capsys):
    point = "-5,-20,-70,-254;10,30,100,354"
    assert main(["forms", "m2", "--k", "2", "--n", "5", "--matrix=" + point, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == {"$frac": "11/4320000"}


def test_help_lists_both_actions(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["forms", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert "polygon" in text and "m2" in text
