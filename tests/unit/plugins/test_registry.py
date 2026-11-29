"""Plugin registry: loading the example plugin, isolation of failures, discovery, rollback and cleanup."""

from __future__ import annotations

import importlib.metadata
import sys
import tomllib
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from amplituhedron.experiments.config import ExperimentConfig, available_tasks, get_task
from amplituhedron.numerical import crossval
from amplituhedron.plugins.registry import (
    ENTRY_POINT_GROUP,
    discover_plugins,
    load_plugin,
    loaded_plugins,
    unload_all,
)

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "plugin_example" / "amp_example_plugin.py"
EXAMPLE_PROJECT = Path(__file__).resolve().parents[3] / "examples" / "plugin_example" / "pyproject.toml"


@pytest.fixture(autouse=True)
def clean_registries():
    unload_all()
    yield
    unload_all()


class _Broken:
    name = "broken-plugin"
    version = "0.0.1"

    def register(self, api):
        api.add_method("det", "half_registered", lambda m: 0)
        raise RuntimeError("register failed on purpose")


class _Good:
    name = "good-plugin"
    version = "2.0"

    def register(self, api):
        api.add_method("det", "good_registered", lambda m: 0)


def test_example_plugin_registers_laplace_and_the_check_task_from_its_file():
    info = load_plugin(EXAMPLE)
    assert info.status == "loaded", info.error
    assert info.name == "amp-example"
    assert info.version == "0.1.0"
    assert "method:det/laplace" in info.registered
    assert "task:laplace-check" in info.registered
    assert info.source.startswith("file:")


def test_example_method_is_included_in_cross_validation_and_still_agrees():
    load_plugin(EXAMPLE)
    matrix = [[2, 1, 0], [1, 3, 4], [0, 5, 6]]
    report = crossval.cross_validate("det", matrix)
    assert "laplace" in report.value["values"]
    assert report.value["agree"] is True
    assert Fraction(report.value["values"]["laplace"]) == Fraction(-10)


def test_example_experiment_task_runs_and_reports_agreement():
    load_plugin(EXAMPLE)
    config = ExperimentConfig(name="laplace-test", task="laplace-check", parameters={"size": 4}, seed=3)
    result = get_task("laplace-check")(config, np.random.default_rng(3), lambda *args: None)
    assert result["size"] == 4
    assert result["agree"] is True
    assert "laplace" in result["methods"]


def test_a_plugin_whose_register_raises_is_reported_and_rolled_back():
    failed = load_plugin(_Broken())
    assert failed.status == "failed"
    assert "RuntimeError" in failed.error
    assert "half_registered" not in crossval.methods("det")

    good = load_plugin(_Good())
    assert good.status == "loaded"
    statuses = [info.status for info in loaded_plugins()]
    assert statuses == ["failed", "loaded"]
    assert "good_registered" in crossval.methods("det")


def test_a_plugin_object_without_register_is_reported_as_failed():
    class NoRegister:
        name = "no-register"
        version = "0.1"

    info = load_plugin(NoRegister())
    assert info.status == "failed"
    assert "register" in info.error
    assert [i.name for i in loaded_plugins()] == ["no-register"]


def test_duplicate_plugin_name_is_rejected_without_calling_register_again():
    load_plugin(_Good())
    second = load_plugin(_Good())
    assert second.status == "failed"
    assert "already loaded" in second.error
    assert crossval.methods("det").count("good_registered") == 1


def test_missing_plugin_file_is_reported_not_raised():
    info = load_plugin("/nonexistent-plugin-folder/missing_plugin.py")
    assert info.status == "failed"
    assert "no plugin file" in info.error


def test_plugin_file_with_a_syntax_error_is_reported(tmp_path):
    path = tmp_path / "broken_syntax.py"
    path.write_text("def register(api:\n", encoding="utf-8")
    info = load_plugin(path)
    assert info.status == "failed"
    assert "SyntaxError" in info.error


def test_plugin_module_with_lowercase_attributes_is_accepted(tmp_path):
    path = tmp_path / "lowercase_plugin.py"
    path.write_text(
        "name = 'lowercase-plugin'\nversion = '1.0'\n\n"
        "def register(api):\n    api.add_method('det', 'lowercase_method', lambda m: 7)\n",
        encoding="utf-8",
    )
    info = load_plugin(path)
    assert info.status == "loaded", info.error
    assert info.name == "lowercase-plugin"
    assert "lowercase_method" in crossval.methods("det")


def test_unload_all_removes_registrations_and_forgets_attempts():
    load_plugin(EXAMPLE)
    load_plugin(_Good())
    assert "laplace" in crossval.methods("det")
    assert "laplace-check" in available_tasks()
    unload_all()
    assert loaded_plugins() == []
    assert "laplace" not in crossval.methods("det")
    assert "good_registered" not in crossval.methods("det")
    assert "laplace-check" not in available_tasks()
    assert not [name for name in sys.modules if name.startswith("amplituhedron_plugin_")]


def test_discover_plugins_loads_entry_points_and_isolates_a_broken_one(monkeypatch):
    def fake_load():
        return _Good()

    def broken_load():
        raise ImportError("entry point cannot be imported")

    entries = [
        SimpleNamespace(name="good", value="pkg:good", load=fake_load),
        SimpleNamespace(name="bad", value="pkg:bad", load=broken_load),
    ]
    seen_groups = []

    def fake_entry_points(group):
        seen_groups.append(group)
        return entries

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    infos = discover_plugins()
    assert seen_groups == [ENTRY_POINT_GROUP]
    assert [info.status for info in infos] == ["loaded", "failed"]
    assert "ImportError" in infos[1].error
    assert "good_registered" in crossval.methods("det")

    again = discover_plugins()
    assert [info.status for info in again] == ["loaded", "failed"]
    assert crossval.methods("det").count("good_registered") == 1


def test_example_package_advertises_the_entry_point_group_it_is_discovered_through():
    project = tomllib.loads(EXAMPLE_PROJECT.read_text(encoding="utf-8"))
    entry_points = project["project"]["entry-points"][ENTRY_POINT_GROUP]
    assert entry_points == {"amp-example": "amp_example_plugin"}
