"""Release criteria asserted from the source tree: features, notebooks, images, references, files, version."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import amplituhedron
from amplituhedron.core.features import feature_status
from amplituhedron.research.references import load_references

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
SOURCE = REPO / "src" / "amplituhedron"
FIGURES = DOCS / "_static" / "figures"
GENERATED = {"_generated", "_build"}
KEY = r"[A-Z][A-Za-z]+\d{4}[a-z]?"
CITATION = re.compile(rf"\[({KEY}(?:\s*,\s*{KEY})*)(?:,[^\]\n]*)?\]")
ENGINES = [
    "Foundation",
    "Positive Grassmannian",
    "Positroids and plabic graphs",
    "Tree amplituhedron",
    "Canonical forms",
    "Amplitudes and kinematics",
    "Integrals and cluster algebras",
    "Numerical, algebraic and high-performance methods",
    "Experiments and research tools",
    "Visualisation",
    "Assistant",
    "Interfaces",
    "Documentation and notebooks",
    "Quality and verification",
]


def authored_pages() -> list[Path]:
    """The documentation pages written by hand: every Markdown file outside the generated folders."""
    return sorted(path for path in DOCS.rglob("*.md") if not GENERATED & set(path.relative_to(DOCS).parts))


def embedded_images() -> dict[Path, list[str]]:
    """Every local image embedded in the README or an authored page, with the files that embed it."""
    found: dict[Path, list[str]] = {}
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r'(?:src|srcset)="([^"]+)"', readme):
        if not target.startswith(("http://", "https://")):
            found.setdefault((REPO / target).resolve(), []).append("README.md")
    for page in authored_pages():
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text):
            if not target.startswith(("http://", "https://")):
                found.setdefault((page.parent / target).resolve(), []).append(str(page.relative_to(REPO)))
    return found


def cited_keys(text: str) -> set[str]:
    """Reference keys written in square brackets, such as ``[Postnikov2006]`` or ``[Lam2015, Section 3]``."""
    return {key for group in CITATION.findall(text) for key in re.split(r"\s*,\s*", group)}


def prose_of_page(text: str) -> str:
    """A page without its fenced code blocks: a key inside example code is data, not a citation."""
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def prose_of_docstring(text: str) -> str:
    """A docstring without its doctest examples (each runs from a ``>>>`` line to the next blank line)."""
    kept: list[str] = []
    inside = False
    for line in text.splitlines():
        if line.strip().startswith(">>>"):
            inside = True
        elif not line.strip():
            inside = False
        if not inside:
            kept.append(line)
    return "\n".join(kept)


def docstrings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [
        tree,
        *(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)),
    ]
    return [ast.get_docstring(node, clean=False) or "" for node in nodes]


def test_every_core_and_research_feature_and_sixty_assistant_features_are_implemented():
    rows = feature_status()
    by_kind = {kind: [row for row in rows if row["kind"] == kind] for kind in ("core", "research", "ai")}
    assert len(by_kind["core"]) == 4 and len(by_kind["research"]) == 55
    for kind in ("core", "research"):
        planned = [row["id"] for row in by_kind[kind] if row["status"] != "implemented"]
        assert not planned, f"{kind} features that are not implemented: {planned}"
    assistant = [row for row in by_kind["ai"] if row["status"] == "implemented"]
    assert len(assistant) >= 60, f"only {len(assistant)} assistant features are implemented"


def test_twenty_two_notebook_sources_and_generated_notebooks_exist():
    sources = sorted(path.stem for path in (REPO / "notebooks" / "src").glob("[0-9][0-9]_*.py"))
    generated = sorted(path.stem for path in (REPO / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    assert len(sources) == 22
    assert generated == sources
    assert [stem[:2] for stem in sources] == [f"{number:02d}" for number in range(1, 23)]


def test_generated_notebooks_are_executed_json():
    for path in sorted((REPO / "notebooks").glob("[0-9][0-9]_*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        assert code, f"{path.name} has no code cells"
        assert any(cell.get("execution_count") for cell in code), f"{path.name} was not executed"


def test_at_least_fifty_distinct_images_are_embedded_and_all_exist():
    images = embedded_images()
    assert len(images) >= 50, f"only {len(images)} distinct images are embedded"
    missing = {str(path): users[:2] for path, users in images.items() if not path.is_file()}
    assert not missing, f"embedded images that do not exist: {missing}"


def test_every_figure_of_the_manifest_is_embedded_somewhere():
    manifest = json.loads((FIGURES / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) >= 50
    embedded = {path.name for path in embedded_images()}
    unused = sorted(entry["file"] for entry in manifest if entry["file"] not in embedded)
    assert not unused, f"figures that no page embeds: {unused}"
    assert all((FIGURES / entry["file"]).is_file() for entry in manifest)


def test_every_reference_cited_in_the_documentation_exists():
    known = {reference.key for reference in load_references()}
    cited: set[str] = set()
    for page in authored_pages():
        unknown = cited_keys(prose_of_page(page.read_text(encoding="utf-8"))) - known
        assert not unknown, f"{page.relative_to(REPO)} cites unknown keys {sorted(unknown)}"
        cited |= cited_keys(prose_of_page(page.read_text(encoding="utf-8")))
    assert len(cited) >= 20, "the documentation should cite its sources"


def test_every_reference_cited_in_a_docstring_exists():
    known = {reference.key for reference in load_references()}
    cited: set[str] = set()
    for path in sorted(SOURCE.rglob("*.py")):
        for text in docstrings(path):
            keys = cited_keys(prose_of_docstring(text))
            assert keys <= known, f"{path.relative_to(REPO)} cites unknown keys {sorted(keys - known)}"
            cited |= keys
    assert len(cited) >= 20, "the docstrings should cite their sources"


def test_every_key_of_the_database_has_the_shape_the_citation_pattern_finds():
    for reference in load_references():
        assert cited_keys(f"[{reference.key}]") == {reference.key}, reference.key


def test_the_citation_helpers_ignore_examples_and_find_prose():
    assert cited_keys("see [Postnikov2006] and [Lam2015, Section 3]") == {"Postnikov2006", "Lam2015"}
    assert cited_keys("the set [n] and the list [1, 2]") == set()
    assert cited_keys(prose_of_page("text\n```python\n>>> f('[Fake2099]')\n```\n[Oh2011]")) == {"Oh2011"}
    docstring = "Proved in [Oh2011].\n\n>>> g('[Fake2020]')\n'[Fake2020]'\n\nSee [Lam2015]."
    assert cited_keys(prose_of_docstring(docstring)) == {"Oh2011", "Lam2015"}


def test_the_release_files_exist():
    for name in ("llms.txt", "sdk/openapi.json", "sdk/js/amplituhedron.js", "CITATION.cff", "LICENSE"):
        path = REPO / name
        assert path.is_file() and path.stat().st_size > 0, f"{name} is missing or empty"
    datasets = sorted(path.name for path in (REPO / "datasets" / "reference").glob("positroids_k*_n*.json"))
    assert datasets == [
        "positroids_k1_n3.json",
        "positroids_k1_n4.json",
        "positroids_k2_n4.json",
        "positroids_k2_n5.json",
        "positroids_k3_n6.json",
    ]
    json.loads((REPO / "sdk" / "openapi.json").read_text(encoding="utf-8"))


def test_the_version_is_the_same_everywhere():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    cited = re.search(r"^version:\s*\"?([^\s\"]+)\"?\s*$", citation, flags=re.MULTILINE)
    assert cited, "CITATION.cff has no version"
    assert project["version"] == amplituhedron.__version__ == cited.group(1)
    package = json.loads((REPO / "sdk" / "js" / "package.json").read_text(encoding="utf-8"))
    assert package["version"] == project["version"]


def test_the_changelog_has_a_complete_entry_for_this_version():
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(r"^## \[([^\]]+)\] - (\S+)$", changelog, flags=re.MULTILINE)
    assert heading, "the changelog has no version heading"
    version, date = heading.groups()
    assert version == amplituhedron.__version__
    citation = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    released = re.search(r"^date-released:\s*\"?(\d{4}-\d{2}-\d{2})\"?\s*$", citation, flags=re.MULTILINE)
    assert released and date == released.group(1), "the changelog and CITATION.cff disagree about the date"
    sections = re.findall(r"^### (.+)$", changelog, flags=re.MULTILINE)
    assert sections == ENGINES
    for section in re.split(r"^### .+$", changelog, flags=re.MULTILINE)[1:]:
        assert len(re.findall(r"^- ", section, flags=re.MULTILINE)) >= 2, (
            "each engine needs at least two entries"
        )
