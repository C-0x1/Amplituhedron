"""The README: its images, links, HTML, headings, counts and the code it shows."""

from __future__ import annotations

import contextlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path

from amplituhedron.core.features import feature_status

REPO = Path(__file__).resolve().parents[2]
README = (REPO / "README.md").read_text(encoding="utf-8")
FIGURES = "docs/_static/figures/"
PLACEHOLDER = "OWN" + "ER"  # written in two parts so that replacing the placeholder leaves this test intact
VOID_TAGS = {"img", "br", "source", "hr"}
IGNORED_FOLDERS = ("docs/_build/", "docs/_generated/", "docs/api/generated/", "dist/", "build/")
HEADINGS = [
    "Quick start",
    "Gallery",
    "Notebooks",
    "Assistant",
    "Interfaces",
    "Scientific integrity",
    "Citing",
]


def without_code(text: str) -> str:
    """The text without fenced code blocks and inline code, which may hold angle brackets."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.sub(r"`[^`\n]*`", "", text)


PROSE = without_code(README)


def image_sources() -> list[str]:
    return re.findall(r'(?:src|srcset)="([^"]+)"', PROSE)


def link_targets() -> list[str]:
    markdown = re.findall(r"\]\(([^)\s]+)\)", PROSE)
    anchors = re.findall(r'href="([^"]+)"', PROSE)
    return markdown + anchors


def is_external(target: str) -> bool:
    return target.startswith(("http://", "https://", "mailto:"))


def slug(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation removed, spaces as hyphens."""
    kept = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return kept.replace(" ", "-")


def headings() -> list[str]:
    fenced = re.sub(r"```.*?```", "", README, flags=re.DOTALL)
    found = re.findall(r"^#{1,6} (.+)$", fenced, flags=re.MULTILINE)
    return found + re.findall(r"<h1[^>]*>(.*?)</h1>", fenced)


def test_at_least_fifty_distinct_figures_are_embedded_and_all_exist():
    figures = {source for source in image_sources() if source.startswith(FIGURES)}
    assert len(figures) >= 50, f"only {len(figures)} distinct figures are embedded"
    missing = sorted(source for source in figures if not (REPO / source).is_file())
    assert not missing, f"figures that do not exist: {missing}"


def test_most_figures_are_visible_without_opening_a_details_block():
    visible = re.sub(r"<details>.*?</details>", "", PROSE, flags=re.DOTALL)
    figures = {source for source in re.findall(r'(?:src|srcset)="([^"]+)"', visible) if FIGURES in source}
    assert len(figures) >= 50


def test_every_image_has_alternative_text():
    tags = re.findall(r"<img\b[^>]*>", PROSE)
    assert tags
    without = [tag for tag in tags if not re.search(r'\balt="', tag)]
    assert not without, f"images without an alt attribute: {without[:3]}"
    empty = [tag for tag in tags if 'alt=""' in tag and "divider.png" not in tag]
    assert not empty, f"only the decorative divider may have empty alternative text: {empty[:3]}"


def test_every_relative_link_and_image_resolves_to_a_tracked_path():
    targets = [target for target in image_sources() + link_targets() if not is_external(target)]
    assert targets
    for target in targets:
        if target.startswith("#"):
            continue
        path = target.split("#", 1)[0]
        assert not path.startswith(("/", "..")), f"{target} is not a path inside the repository"
        assert (REPO / path).exists(), f"{target} does not exist"
        assert not path.startswith(IGNORED_FOLDERS), f"{target} points into a folder that is not committed"


def test_every_anchor_link_points_at_a_heading():
    slugs = {slug(heading) for heading in headings()}
    anchors = [target[1:] for target in link_targets() if target.startswith("#")]
    assert len(anchors) >= 8
    missing = sorted(set(anchors) - slugs)
    assert not missing, f"anchors without a heading: {missing}"


def test_the_required_headings_are_present():
    present = set(headings())
    assert all(heading in present for heading in HEADINGS), sorted(set(HEADINGS) - present)
    assert "Amplituhedron" in present


def test_html_tags_are_balanced():
    class Balance(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[str] = []
            self.problems: list[str] = []

        def handle_starttag(self, tag, attrs):
            if tag not in VOID_TAGS:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if tag in VOID_TAGS:
                return
            if not self.stack or self.stack[-1] != tag:
                self.problems.append(f"</{tag}> at line {self.getpos()[0]} closes {self.stack[-1:]}")
            else:
                self.stack.pop()

    parser = Balance()
    parser.feed(PROSE)
    parser.close()
    assert not parser.problems, parser.problems[:5]
    assert not parser.stack, f"unclosed tags: {parser.stack[:5]}"


def test_the_hero_serves_a_dark_and_a_light_image():
    assert '<source media="(prefers-color-scheme: dark)" srcset="docs/_static/figures/hero.png">' in README
    assert 'src="docs/_static/figures/hero_light.png"' in README
    assert README.lstrip().startswith('<p align="center">')


def test_the_placeholder_account_appears_only_inside_urls():
    urls = re.findall(r"https?://[^\s\"')>]+", README)
    outside = README
    for url in urls:
        outside = outside.replace(url, "")
    assert PLACEHOLDER not in outside


def test_the_tour_runs_and_its_pasted_output_is_the_true_output():
    match = re.search(
        r"### Sixty-second tour\s+```python\n(.*?)```\s+```text\n(.*?)```", README, flags=re.DOTALL
    )
    assert match, "the tour needs a python block followed by a text block with its output"
    code, pasted = match.groups()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "README tour", "exec"), {"__name__": "__readme_tour__"})
    assert printed.getvalue().strip() == pasted.strip()
    assert "131 positroid cells" in pasted and "13/18000" in pasted and "totally-positive" in pasted


def test_the_feature_counts_are_the_current_counts():
    rows = feature_status()
    for kind, label in (("core", "Core"), ("research", "Research"), ("ai", "Assistant")):
        chosen = [row for row in rows if row["kind"] == kind]
        done = sum(row["status"] == "implemented" for row in chosen)
        assert f"| {label} | {done} of {len(chosen)} |" in README
    done = sum(row["status"] == "implemented" for row in rows)
    assert f"**{done} of {len(rows)}**" in README
    listed = set(re.findall(r"^\| `([A-Z]+\d+)` \|", README, flags=re.MULTILINE))
    assert listed == {row["id"] for row in rows}


def test_all_twenty_two_notebooks_are_linked():
    linked = set(re.findall(r"\]\((notebooks/\d\d_[a-z0-9_]+\.ipynb)\)", README))
    on_disk = {f"notebooks/{path.name}" for path in (REPO / "notebooks").glob("[0-9][0-9]_*.ipynb")}
    assert len(on_disk) == 22
    assert linked == on_disk


def test_long_tables_are_folded():
    assert README.count("<details>") == README.count("</details>") >= 5
    assert README.count("<summary>") == README.count("<details>")


def test_no_key_material_is_shown():
    assert not re.search(r"(?:sk-ant-|sk-|xai-)[A-Za-z0-9_\-]{16,}", README)
