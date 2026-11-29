"""Plugin interface: validation, forwarding to each registry, duplicate rejection and rollback."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments import benchmarks, config
from amplituhedron.numerical import crossval
from amplituhedron.plugins.interface import PARAMETERIZATIONS, PluginAPI, PluginInfo, validate_plugin
from amplituhedron.viz import figures


class _Good:
    name = "good-plugin"
    version = "1.2.3"

    def register(self, api):
        api.add_method("det", "test_identity_det", lambda m: m[0][0] * m[1][1] - m[0][1] * m[1][0])


def test_validate_plugin_returns_name_and_version():
    assert validate_plugin(_Good()) == ("good-plugin", "1.2.3")


def test_validate_plugin_rejects_object_without_register():
    class NoRegister:
        name = "no-register"
        version = "0.1"

    with pytest.raises(ValidationError, match="register"):
        validate_plugin(NoRegister())


def test_validate_plugin_rejects_non_callable_register():
    class Bad:
        name = "bad-register"
        version = "0.1"
        register = 3

    with pytest.raises(ValidationError, match="register"):
        validate_plugin(Bad())


def test_validate_plugin_rejects_malformed_name_and_version():
    class BadName:
        name = "has space"
        version = "0.1"

        def register(self, api):
            return None

    class NoVersion:
        name = "fine"
        version = "  "

        def register(self, api):
            return None

    with pytest.raises(ValidationError, match="name"):
        validate_plugin(BadName())
    with pytest.raises(ValidationError, match="version"):
        validate_plugin(NoVersion())


def test_add_method_registers_and_rollback_removes_it():
    api = PluginAPI("tester")
    api.add_method("det", "test_api_method", lambda m: 1, exact=True)
    assert "test_api_method" in crossval.methods("det")
    assert api.registered == ["method:det/test_api_method"]
    api.rollback()
    assert "test_api_method" not in crossval.methods("det")
    assert api.registered == []


def test_duplicate_method_is_rejected_by_the_registry():
    api = PluginAPI("tester")
    api.add_method("det", "test_duplicate_method", lambda m: 1)
    with pytest.raises(ValidationError):
        api.add_method("det", "test_duplicate_method", lambda m: 2)
    api.rollback()


def test_add_task_registers_and_rollback_removes_it():
    api = PluginAPI("tester")
    api.add_task("test-api-task", lambda cfg, rng, step: {"value": 1})
    assert "test-api-task" in config.available_tasks()
    api.rollback()
    assert "test-api-task" not in config.available_tasks()


def test_add_benchmark_registers_and_rollback_removes_it():
    api = PluginAPI("tester")
    api.add_benchmark("test-api-benchmark", lambda: 5, description="five")
    assert (
        "test-api-benchmark" in benchmarks.run_regression_suite(directory="/nonexistent-dir").value["names"]
    )
    api.rollback()
    assert (
        "test-api-benchmark"
        not in benchmarks.run_regression_suite(directory="/nonexistent-dir").value["names"]
    )


def test_add_figure_registers_and_rollback_removes_it():
    api = PluginAPI("tester")
    api.add_figure("test-api-figure", "Title", "Caption.", "Alt text.", lambda: None)
    assert "test-api-figure" in figures.registered_figures()
    api.rollback()
    assert "test-api-figure" not in figures.registered_figures()


def test_add_tool_is_held_locally_and_validated():
    api = PluginAPI("tester")
    api.add_tool("summarise_cells", "Summarise a cell census.", lambda k, n: k * n, {"type": "object"})
    assert api.tools["summarise_cells"]["description"] == "Summarise a cell census."
    with pytest.raises(ValidationError, match="already"):
        api.add_tool("summarise_cells", "again", lambda: None)
    with pytest.raises(ValidationError, match="identifier"):
        api.add_tool("not a name", "bad", lambda: None)
    with pytest.raises(ValidationError, match="callable"):
        api.add_tool("uncallable", "bad", 3)
    api.rollback()
    assert api.tools == {}


def test_add_parameterization_registers_rejects_duplicates_and_rolls_back():
    api = PluginAPI("tester")

    def point_to_config(point):
        return {"point": point}

    api.add_parameterization("test-api-param", point_to_config)
    assert PARAMETERIZATIONS["test-api-param"] is point_to_config
    with pytest.raises(ValidationError, match="already"):
        api.add_parameterization("test-api-param", point_to_config)
    with pytest.raises(ValidationError, match="callable"):
        api.add_parameterization("test-api-param-2", 3)
    api.rollback()
    assert "test-api-param" not in PARAMETERIZATIONS


def test_rollback_continues_when_an_undo_action_fails():
    api = PluginAPI("tester")
    api.add_method("det", "test_survives_rollback", lambda m: 1)

    def broken():
        raise RuntimeError("undo failed")

    api._record("broken:undo", broken)
    api.rollback()
    assert "test_survives_rollback" not in crossval.methods("det")


def test_plugin_info_is_immutable_and_records_fields():
    info = PluginInfo("p", "1.0", "file:///tmp/p.py", "loaded", None, ("method:det/p",))
    assert info.registered == ("method:det/p",)
    with pytest.raises(AttributeError):
        info.status = "failed"  # type: ignore[misc]


def test_a_full_plugin_registers_through_the_api_and_cross_validates():
    api = PluginAPI("good-plugin")
    try:
        _Good().register(api)
        report = crossval.cross_validate("det", [[2, 1], [1, 3]])
        assert "test_identity_det" in report.value["values"]
        assert report.value["values"]["test_identity_det"] == 5
    finally:
        api.rollback()
    assert "test_identity_det" not in crossval.methods("det")
