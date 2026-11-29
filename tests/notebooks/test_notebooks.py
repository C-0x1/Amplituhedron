"""Structural tests of the notebooks: fast, with no execution.

The notebooks are executed by ``python scripts/build_notebooks.py --check``; these tests only check that every
source is well formed and that its generated notebook is in step with it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

jupytext = pytest.importorskip("jupytext")
nbformat = pytest.importorskip("nbformat")

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("build_notebooks", ROOT / "scripts" / "build_notebooks.py")
assert _SPEC is not None and _SPEC.loader is not None
builder = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(builder)

SOURCES = builder.source_files()
REQUIRED_HEADINGS = ("Validation", "Observations", "References")


def _headings(nb) -> list[str]:
    found = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            found += [line.lstrip("#").strip() for line in cell.source.splitlines() if line.startswith("#")]
    return found


def test_sources_are_numbered_consecutively_from_one():
    numbers = [int(path.name[:2]) for path in SOURCES]
    assert numbers == list(range(1, len(numbers) + 1))


def test_only_selects_one_source():
    if not SOURCES:
        assert builder.source_files("01") == []
        return
    assert builder.source_files("1") == [SOURCES[0]]


def test_main_with_no_matching_source_exits_zero(capsys):
    assert builder.main(["--only", "99", "--check"]) == 0
    assert "no sources" in capsys.readouterr().out


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_source_starts_with_a_markdown_title(path):
    nb = builder.convert(path)
    first = nb.cells[0]
    assert first.cell_type == "markdown"
    assert first.source.startswith("# ")


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_source_has_the_required_sections(path):
    headings = _headings(builder.convert(path))
    for required in REQUIRED_HEADINGS:
        assert any(heading.startswith(required) for heading in headings), (
            f"{path.name}: no '{required}' section"
        )


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_generated_notebook_matches_its_source(path):
    target = builder.target_of(path)
    assert target.is_file(), f"run python scripts/build_notebooks.py --only {path.name[:2]}"
    generated = nbformat.read(target, as_version=4)
    source = builder.convert(path)
    assert len(generated.cells) == len(source.cells)
    assert [cell.source for cell in generated.cells] == [cell.source for cell in source.cells]


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_generated_notebook_has_no_error_output(path):
    target = builder.target_of(path)
    if not target.is_file():
        pytest.skip("not generated yet")
    generated = nbformat.read(target, as_version=4)
    for cell in generated.cells:
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error"
