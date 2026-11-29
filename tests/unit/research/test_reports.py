"""Reports: Markdown, HTML and LaTeX rendering, status labels, experiment records and file output."""

from __future__ import annotations

import re

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.research.report_formats import STATUS_LABELS
from amplituhedron.research.reports import ReportBuilder, report_from_experiments

EQUATION = r"\#\,\mathrm{cells}(1,n) = 2^n - 1"


@pytest.fixture
def census_record():
    config = ExperimentConfig(name="census-gr24", task="cell_census", parameters={"k": 2, "n": 4})
    return ExperimentRunner(config).run()


@pytest.fixture
def full_report(tmp_path):
    figure = tmp_path / "figure.png"
    figure.write_bytes(b"\x89PNG\r\n\x1a\n")
    report = ReportBuilder("Cells & Sign Flips")
    report.add_section("Setting", "Positive Grassmannian of rank one.\n\nSecond paragraph.")
    report.add_definition("def.positroid-cell")
    report.add_equation(EQUATION, status="exact", label="gr1-cells")
    report.add_table([["n", "cells"], [1, 1], [2, 3]])
    report.add_figure(figure, "A tiny figure")
    report.add_references(["Postnikov2006"])
    return report


def test_one_of_each_element_renders_in_all_three_formats(full_report):
    markdown = full_report.render_markdown()
    html_text = full_report.render_html()
    latex = full_report.render_latex()
    for text in (markdown, html_text):
        assert "Cells & Sign Flips" in text or "Cells &amp; Sign Flips" in text
        assert "Status of statements" in text
        assert "\\mathrm{cells}(1,n) = 2^n - 1" in text
    assert "Cells \\& Sign Flips" in latex
    assert r"\[" in latex and "\\mathrm{cells}(1,n) = 2^n - 1" in latex
    assert "Status of statements" in latex
    assert "Definition: Positroid cell" in markdown


def test_status_table_groups_statements_by_label(full_report):
    markdown = full_report.render_markdown()
    rows = [line for line in markdown.splitlines() if line.startswith("| exact |")]
    assert len(rows) == 1
    assert "gr1-cells" in rows[0]


def test_unlabelled_equation_is_recorded_as_a_conjecture():
    report = ReportBuilder("Default status")
    report.add_equation("x = y", label="guess")
    assert re.search(r"\| conjecture \| guess \|", report.render_markdown())


def test_empty_status_table_still_appears():
    markdown = ReportBuilder("Empty").render_markdown()
    assert "| none | | |" in markdown


def test_report_from_experiments_includes_the_configuration_hash(census_record):
    report = report_from_experiments([census_record], "Census")
    digest = ExperimentConfig.from_dict(census_record.to_dict()["config"]).config_hash()
    assert digest in report.render_markdown()
    assert digest in report.render_html()
    assert digest in report.render_latex()


def test_experiment_status_defaults_to_numerical_and_can_be_exact(census_record):
    report = ReportBuilder("Experiment status")
    report.add_experiment(census_record)
    assert "| numerical |" in report.render_markdown()
    exact = ReportBuilder("Experiment status")
    exact.add_experiment(census_record, status="exact")
    assert "| exact |" in exact.render_markdown()


def test_every_report_ends_with_a_reproducibility_appendix(full_report):
    for text in (full_report.render_markdown(), full_report.render_latex()):
        assert text.index("Reproducibility appendix") > text.index("Status of statements")
    markdown = full_report.render_markdown()
    assert "amplituhedron" in markdown.split("## Reproducibility appendix")[1]


def test_html_loads_mathjax_from_the_cdn_only(full_report):
    html_text = full_report.render_html()
    assert "cdn.jsdelivr.net/npm/mathjax" in html_text
    urls = set(re.findall(r"https?://[^\s\"')]+", html_text))
    assert urls == {"https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"}


def test_html_escapes_text_content():
    report = ReportBuilder("<script>alert(1)</script>")
    report.add_section("Note", "a < b & c")
    html_text = report.render_html()
    assert "<script>alert(1)</script>" not in html_text.split("<style>")[0]
    assert "a &lt; b &amp; c" in html_text


def test_save_chooses_the_format_from_the_suffix(full_report, tmp_path):
    markers = {
        "report.md": "# Cells & Sign Flips",
        "report.html": "<!doctype html>",
        "report.tex": r"\documentclass",
    }
    for name, marker in markers.items():
        target = full_report.save(tmp_path / "out" / name)
        assert target.is_file()
        assert marker in target.read_text(encoding="utf-8")
    with pytest.raises(ValidationError):
        full_report.save(tmp_path / "report.pdf")


def test_invalid_inputs_are_refused(tmp_path):
    report = ReportBuilder("Checks")
    with pytest.raises(ValidationError):
        ReportBuilder("  ")
    with pytest.raises(ValidationError):
        report.add_equation("x = 1", status="theorem-ish")
    with pytest.raises(ValidationError):
        report.add_equation("   ")
    with pytest.raises(ValidationError):
        report.add_definition("thm.cells")
    with pytest.raises(ValidationError):
        report.add_figure(tmp_path / "missing.png", "absent")
    with pytest.raises(ValidationError):
        report.add_table([])
    with pytest.raises(ValidationError):
        report.add_table([["a", "b"], ["only one"]])
    with pytest.raises(ValidationError):
        report.add_references(["NoSuchKey2099"])
    with pytest.raises(ValidationError):
        report.add_section("")


def test_status_labels_are_the_four_required_categories():
    assert set(STATUS_LABELS) == {"theorem", "exact", "numerical", "conjecture"}
