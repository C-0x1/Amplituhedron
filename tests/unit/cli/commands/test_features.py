import json

from amplituhedron.cli.app import main


def test_features_table(capsys):
    assert main(["features", "--kind", "core"]) == 0
    out = capsys.readouterr().out
    assert "C1" in out and "implemented" in out


def test_features_json(capsys):
    assert main(["features", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {"id", "status", "modules"} <= set(rows[0])
