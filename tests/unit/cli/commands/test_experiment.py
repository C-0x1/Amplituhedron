"""Tests of the ``experiment`` command: run, list, show and reproduce stored runs."""

from __future__ import annotations

import json

import pytest

from amplituhedron.cli.app import main


def test_run_stores_the_record_and_reports_its_outputs(tmp_path, capsys):
    registry = tmp_path / "runs.sqlite"
    assert (
        main(
            [
                "experiment",
                "run",
                "--task",
                "cell_census",
                "--param",
                "k=2",
                "--param",
                "n=4",
                "--registry",
                str(registry),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "done"
    assert payload["outputs"]["total"] == 33
    assert payload["id"]


def test_list_shows_the_stored_run(tmp_path, capsys):
    registry = tmp_path / "runs.sqlite"
    main(
        [
            "experiment",
            "run",
            "--task",
            "cell_census",
            "--param",
            "k=2",
            "--param",
            "n=4",
            "--registry",
            str(registry),
            "--json",
        ]
    )
    run_id = json.loads(capsys.readouterr().out)["id"]
    assert main(["experiment", "list", "--registry", str(registry), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["runs"]
    assert [row["id"] for row in listed] == [run_id]
    assert listed[0]["task"] == "cell_census"


def test_show_returns_the_stored_configuration(tmp_path, capsys):
    registry = tmp_path / "runs.sqlite"
    main(
        [
            "experiment",
            "run",
            "--task",
            "cell_census",
            "--param",
            "k=2",
            "--param",
            "n=4",
            "--registry",
            str(registry),
            "--json",
        ]
    )
    run_id = json.loads(capsys.readouterr().out)["id"]
    assert main(["experiment", "show", run_id, "--registry", str(registry)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["config"]["task"] == "cell_census"
    assert record["config"]["parameters"] == {"k": 2, "n": 4}


def test_reproduce_agrees_with_the_stored_outputs(tmp_path, capsys):
    registry = tmp_path / "runs.sqlite"
    main(
        [
            "experiment",
            "run",
            "--task",
            "cell_census",
            "--param",
            "k=2",
            "--param",
            "n=4",
            "--registry",
            str(registry),
            "--json",
        ]
    )
    run_id = json.loads(capsys.readouterr().out)["id"]
    assert main(["experiment", "reproduce", run_id, "--registry", str(registry), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outputs_equal"] is True


def test_a_parameter_without_equals_sign_is_rejected(tmp_path, capsys):
    registry = tmp_path / "runs.sqlite"
    args = ["experiment", "run", "--task", "cell_census", "--param", "k2", "--registry", str(registry)]
    assert main(args) == 2
    assert "key=value" in capsys.readouterr().err


def test_an_unknown_run_id_is_rejected(tmp_path, capsys):
    registry = tmp_path / "runs.sqlite"
    assert main(["experiment", "show", "missing", "--registry", str(registry)]) == 2
    assert "no run" in capsys.readouterr().err


def test_help_lists_every_action(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["experiment", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for action in ("run", "list", "show", "reproduce"):
        assert action in text
