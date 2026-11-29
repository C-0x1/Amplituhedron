"""The capability manifest and llms.txt: both are read from the package and list every tool."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pytest

import amplituhedron
import amplituhedron.ai.manifest as manifest_module
from amplituhedron.ai.labels import Label
from amplituhedron.ai.manifest import SUMMARY, capability_manifest, llms_text, write_llms_txt, write_manifest
from amplituhedron.ai.mcp_server import SUPPORTED
from amplituhedron.ai.toolkit import call_tool, registered_tools
from amplituhedron.core.features import feature_status
from amplituhedron.core.status import Status

ROOT = Path(__file__).resolve().parents[3]
REGENERATE = (
    "llms.txt is out of date; regenerate it from the repository root with: "
    "python -c \"from amplituhedron.ai.manifest import write_llms_txt; write_llms_txt('llms.txt')\""
)


def test_llms_txt_exists_at_the_repository_root_and_lists_every_tool():
    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    assert text.startswith("# Amplituhedron\n\n> ")
    tools = registered_tools()
    assert len(tools) >= 20
    for name in tools:
        assert f"- `{name}(" in text, name


def test_llms_txt_at_the_repository_root_is_up_to_date():
    assert (ROOT / "llms.txt").read_text(encoding="utf-8") == llms_text(ROOT), REGENERATE


def test_llms_txt_has_the_sections_a_language_model_needs():
    text = llms_text(ROOT)
    headings = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)
    assert headings == ["Install", "Entry points", "Tools", "Conventions", "Status labels", "Documentation"]
    assert SUMMARY in text
    assert f"Version {amplituhedron.__version__}." in text
    assert 'pip install -e ".[all]"' in text
    assert "python -m amplituhedron.ai.mcp_server" in text
    assert "amplituhedron features" in text
    for status in Status:
        assert f"- `{status.value}`:" in text
    for label in Label:
        assert f"`{label.value}`" in text


def test_every_link_in_llms_txt_points_to_a_file_of_the_repository():
    links = re.findall(r"\]\(([^)]+)\)", llms_text(ROOT))
    assert "docs/index.md" in links and "docs/01-start/01_installation.md" in links
    for link in links:
        assert (ROOT / link).is_file(), link


def test_a_tool_signature_marks_optional_arguments():
    text = llms_text()
    assert "- `count_cells(k, n)`: " in text
    assert "- `canonical_function_k1(Y, Z, ref=...)`: " in text


def test_llms_text_without_a_repository_only_says_where_the_documentation_is(tmp_path):
    for text in (llms_text(), llms_text(tmp_path)):
        assert "- The documentation is in the `docs` directory of the repository." in text
        assert "](" not in text


def test_write_llms_txt_writes_the_text_for_its_own_directory(tmp_path):
    (tmp_path / "docs" / "01-start").mkdir(parents=True)
    (tmp_path / "docs" / "index.md").write_text("# Home\n", encoding="utf-8")
    (tmp_path / "docs" / "01-start" / "index.md").write_text("no heading here\n", encoding="utf-8")
    (tmp_path / "docs" / "01-start" / "01_first.md").write_text("intro\n\n# First steps\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Readme\n", encoding="utf-8")
    target = write_llms_txt(tmp_path / "llms.txt")
    text = target.read_text(encoding="utf-8")
    assert target == tmp_path / "llms.txt"
    assert text == llms_text(tmp_path)
    home, section, first = (
        text.index(line) for line in ("[Home](docs/index.md)", "[index]", "[First steps]")
    )
    assert home < section < first
    assert "- [index](docs/01-start/index.md)" in text
    assert "- [First steps](docs/01-start/01_first.md)" in text
    assert "- [README](README.md)" in text


def test_the_manifest_names_the_package_and_its_version():
    manifest = capability_manifest()
    assert manifest["name"] == "amplituhedron"
    assert manifest["version"] == amplituhedron.__version__
    assert manifest["summary"] == SUMMARY
    assert manifest["mcp"] == {
        "transport": "stdio",
        "command": "python -m amplituhedron.ai.mcp_server",
        "protocol_versions": list(SUPPORTED),
    }


def test_the_manifest_lists_every_feature_with_its_status():
    features = capability_manifest()["features"]
    assert features == feature_status()
    assert {row["status"] for row in features} <= {"implemented", "planned"}
    by_id = {row["id"]: row for row in features}
    assert by_id["AI62"]["status"] == "implemented"
    assert by_id["AI62"]["modules"] == ["amplituhedron.ai.manifest"]


def test_the_manifest_lists_every_tool_with_a_schema_that_the_tool_accepts():
    tools = capability_manifest()["tools"]
    assert [tool["name"] for tool in tools] == list(registered_tools())
    for tool in tools:
        assert set(tool) == {"name", "description", "inputSchema", "status"}
        assert tool["inputSchema"]["type"] == "object"
        assert "\n" not in tool["description"]
        assert tool["status"] in {status.value for status in Status}
    count = next(tool for tool in tools if tool["name"] == "count_cells")
    assert set(count["inputSchema"]["properties"]) == {"k", "n"}
    assert call_tool("count_cells", {"k": 2, "n": 4})["result"] == 33


def test_the_manifest_lists_the_command_line_commands():
    commands = capability_manifest()["cli"]
    names = [entry["command"] for entry in commands]
    assert "amplituhedron features" in names
    assert all(entry["command"].startswith("amplituhedron ") for entry in commands)


def test_nested_commands_are_listed_with_their_full_name():
    import argparse

    parser = argparse.ArgumentParser(prog="tool")
    top = parser.add_subparsers(dest="command")
    cells = top.add_parser("cells", help="work with cells")
    inner = cells.add_subparsers(dest="action")
    inner.add_parser("count", help="count the   cells")
    parser.add_argument("--mode", choices=["a", "b"])
    assert manifest_module._walk_commands(parser, "tool") == [
        {"command": "tool cells", "help": "work with cells"},
        {"command": "tool cells count", "help": "count the cells"},
    ]


def test_the_manifest_lists_the_packages_and_explains_the_labels():
    manifest = capability_manifest()
    packages = {entry["name"]: entry["summary"] for entry in manifest["packages"]}
    assert {"amplituhedron.grassmannian", "amplituhedron.positroids", "amplituhedron.tree"} <= set(packages)
    assert "amplituhedron.data" not in packages
    assert all(summary and not summary.startswith('"') for summary in packages.values())
    assert list(manifest["status_labels"]) == [status.value for status in Status]
    assert list(manifest["answer_labels"]) == [label.value for label in Label]


def test_rest_routes_are_empty_when_the_server_cannot_be_imported(monkeypatch):
    monkeypatch.setitem(sys.modules, "amplituhedron.server.app", None)
    assert manifest_module._rest_routes() == []
    assert capability_manifest()["rest"] == []


def test_rest_routes_are_read_from_the_application_when_it_is_available(monkeypatch):
    class Route:
        def __init__(self, path, methods):
            self.path, self.methods = path, methods

    class App:
        routes = (Route("/v1/cells/count", {"GET"}), Route("/health", {"HEAD", "GET"}), object())

    fake = types.ModuleType("amplituhedron.server.app")
    fake.create_app = App
    monkeypatch.setitem(sys.modules, "amplituhedron.server.app", fake)
    assert manifest_module._rest_routes() == [
        {"path": "/health", "methods": ["GET", "HEAD"]},
        {"path": "/v1/cells/count", "methods": ["GET"]},
    ]


def test_rest_routes_include_the_routes_of_included_routers():
    pytest.importorskip("fastapi")
    routes = {route["path"]: route["methods"] for route in manifest_module._rest_routes()}
    assert {"/health", "/v1/cells/count", "/v1/tree/membership", "/v1/ai/ask"} <= set(routes)
    assert "GET" in routes["/health"] and "POST" in routes["/v1/tree/membership"]
    assert len([path for path in routes if path == "/health" or path.startswith("/v1/")]) == 13


def test_rest_routes_merge_the_schema_of_an_application_that_has_one(monkeypatch):
    class Route:
        path, methods = "/health", {"GET"}

    class App:
        routes = (Route(),)

        @staticmethod
        def openapi():
            return {"paths": {"/v1/x": {"post": {}, "parameters": []}, "/health": {"get": {}, "head": {}}}}

    fake = types.ModuleType("amplituhedron.server.app")
    fake.create_app = App
    monkeypatch.setitem(sys.modules, "amplituhedron.server.app", fake)
    assert manifest_module._rest_routes() == [
        {"path": "/health", "methods": ["GET", "HEAD"]},
        {"path": "/v1/x", "methods": ["POST"]},
    ]


def test_write_manifest_writes_json_that_reads_back(tmp_path):
    target = write_manifest(tmp_path / "manifest.json")
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["name"] == "amplituhedron"
    assert len(loaded["tools"]) == len(registered_tools())
    assert loaded["version"] == amplituhedron.__version__
