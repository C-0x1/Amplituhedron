"""Tests of the overview and brand figures."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from amplituhedron.core.status import Status
from amplituhedron.viz.gallery import _overview_data as data
from amplituhedron.viz.gallery import g01_overview

IDS = ["hero", "architecture_layers", "pipeline", "feature_tiles", "module_map", "status_legend"]
ROOT = Path(__file__).resolve().parents[4]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g01_overview, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g01_overview, id, projected=(id == "hero"))


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g01_overview, IDS, tmp_path)


def test_layers_cover_every_sub_package_exactly_once():
    counts = data.module_counts()
    placed = [name for _layer, packages in data.LAYERS for name, _role in packages]
    assert sorted(placed) == sorted(counts)
    assert all(count > 0 for count in counts.values())


def test_every_status_label_has_a_meaning_and_an_example():
    assert set(data.MEANINGS) == set(Status)
    assert all(meaning and example for meaning, example in data.MEANINGS.values())


def test_architecture_title_states_the_counts_of_the_source_tree():
    counts = data.module_counts()
    fig = g01_overview.architecture_layers()
    title = fig.texts[0].get_text()
    plt.close(fig)
    assert title.startswith(f"{len(counts)} sub-packages") and str(sum(counts.values())) in title


def test_pentagon_form_is_finite_inside_the_polygon():
    vertices, form, extent = data.pentagon_form(resolution=40)
    assert vertices.shape == (5, 2) and form.shape == (40, 40)
    assert extent[0] < vertices[:, 0].min() and extent[3] > vertices[:, 1].max()
    centre = form[form.shape[0] // 2, form.shape[1] // 2]
    assert centre == centre and centre < 3.0  # finite and below the display cap


def _script():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_figures_selects_by_module_prefix_and_merges_the_manifest(tmp_path, capsys):
    script = _script()
    assert sorted(script.chosen_ids("g01_overview")) == sorted(IDS)
    assert script.chosen_ids("no_such_module") == []
    previous = [{"id": "kept", "module": "a"}, {"id": "hero", "module": "old"}]
    merged = script.merge_manifest(previous, [{"id": "hero", "module": "b"}])
    assert [entry["id"] for entry in merged] == ["kept", "hero"] and merged[1]["module"] == "b"
    assert script.main(["--only", "no_such_module", "--out", str(tmp_path)]) == 1
    assert script.main(["--only", "g01_overview", "--list"]) == 0
    assert set(capsys.readouterr().out.split()) >= set(IDS)


def test_the_committed_manifest_lists_the_overview_figures(checks):
    manifest = json.loads((checks.FIGURES / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in manifest}
    assert set(IDS) <= set(entries)
    assert all(entries[id]["file"] == f"{id}.png" and entries[id]["alt"] for id in IDS)
