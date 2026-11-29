"""Plugin scaffolding: the template loads as a plugin, and model-written modules are checked statically."""

from __future__ import annotations

import ast

import pytest

from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.plugin_scaffold import SCAFFOLD_PROMPT, check_plugin_source, scaffold_plugin
from amplituhedron.ai.sandbox import check_source
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig, available_tasks
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.plugins.interface import validate_plugin
from amplituhedron.plugins.registry import load_plugin, unload_all

MODULE_FILE = "amp_count_cells_by_plugin.py"

GOOD_MODULE = '''"""A plugin written by a model."""

from fractions import Fraction

NAME = "amp-model-made"
VERSION = "0.2.0"


def register(api):
    api.add_parameterization("amp-model-made-half", lambda point: Fraction(1, 2))
'''


@pytest.fixture(autouse=True)
def _no_plugins_left_behind():
    unload_all()
    yield
    unload_all()


def test_the_template_has_three_files_and_its_module_parses():
    files = scaffold_plugin("Count cells by rank")
    assert sorted(files) == ["README.md", MODULE_FILE, "pyproject.toml"]
    ast.parse(files[MODULE_FILE])
    assert check_plugin_source(files[MODULE_FILE]) == []
    assert 'amp-count-cells-by = "amp_count_cells_by_plugin"' in files["pyproject.toml"]
    assert '[project.entry-points."amplituhedron.plugins"]' in files["pyproject.toml"]
    assert "load_plugin" in files["README.md"]


def test_the_template_loads_as_a_valid_plugin_from_a_temporary_directory(tmp_path):
    files = scaffold_plugin("Count cells by rank")
    for name, source in files.items():
        (tmp_path / name).write_text(source, encoding="utf-8")
    info = load_plugin(tmp_path / MODULE_FILE)
    assert info.status == "loaded", info.error
    assert (info.name, info.version) == ("amp-count-cells-by", "0.1.0")
    assert info.registered == ("task:amp-count-cells-by-task",)
    config = ExperimentConfig(name="demo", task="amp-count-cells-by-task", parameters={"k": 2, "n": 4})
    assert ExperimentRunner(config).run().outputs["cells"] == 33
    unload_all()
    assert "amp-count-cells-by-task" not in available_tasks()


def test_the_template_satisfies_validate_plugin_when_executed(tmp_path):
    source = scaffold_plugin("Sample minors")["amp_sample_minors_plugin.py"]
    namespace: dict = {}
    exec(compile(source, "amp_sample_minors_plugin.py", "exec"), namespace)

    class Loaded:
        name = namespace["NAME"]
        version = namespace["VERSION"]
        register = staticmethod(namespace["register"])

    assert validate_plugin(Loaded) == ("amp-sample-minors", "0.1.0")


def test_the_template_is_deterministic_and_makes_no_model_call():
    client = mock_client([])
    assert scaffold_plugin("Count cells by rank") == scaffold_plugin("Count cells by rank")
    assert client.responder.calls == []


def test_a_description_with_quotes_and_backslashes_still_gives_a_module_that_parses():
    files = scaffold_plugin('Triple """quotes""" and a \\ backslash {with} braces')
    (module,) = [source for name, source in files.items() if name.endswith(".py")]
    ast.parse(module)
    assert check_plugin_source(module) == []


def test_a_valid_model_module_is_used():
    client = mock_client([f"Here is the module.\n\n```python\n{GOOD_MODULE}```\n"])
    files = scaffold_plugin("Count cells by rank", client=client)
    assert files[MODULE_FILE] == GOOD_MODULE
    assert len(client.responder.calls) == 1
    assert SCAFFOLD_PROMPT.name == "scaffold-plugin"


def test_a_model_module_with_a_forbidden_import_is_replaced_by_the_template_with_a_warning():
    bad = GOOD_MODULE.replace("from fractions import Fraction", "import os")
    with pytest.warns(UserWarning, match="import of 'os' is not allowed"):
        files = scaffold_plugin("Count cells by rank", client=mock_client([bad]))
    assert files == scaffold_plugin("Count cells by rank")


def test_a_model_module_without_register_is_replaced_by_the_template_with_a_warning():
    bad = GOOD_MODULE.replace("def register(api):", "def setup(api):")
    with pytest.warns(UserWarning, match="register"):
        files = scaffold_plugin("Count cells by rank", client=mock_client([bad]))
    assert files == scaffold_plugin("Count cells by rank")


def test_check_plugin_source_names_each_missing_piece():
    assert check_plugin_source("x = (")[0].startswith("line 1: syntax error")
    problems = check_plugin_source("NAME = 'not a name'\nVERSION = ''\n")
    assert len(problems) == 3
    assert check_plugin_source("NAME = 'a'\nVERSION = '1'\ndef register():\n    pass") == [
        "the module must define a top-level function register(api)"
    ]


def test_the_plugin_check_allows_typing_but_the_sandbox_check_does_not():
    source = "from typing import Any\nNAME = 'a'\nVERSION = '1'\ndef register(api: Any) -> None:\n    pass"
    assert check_plugin_source(source) == []
    assert check_source(source) != []


@pytest.mark.parametrize("description", ["", "  ...  ", 42])
def test_a_description_without_words_is_refused(description):
    with pytest.raises(ValidationError):
        scaffold_plugin(description)
