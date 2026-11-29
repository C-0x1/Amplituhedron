"""Report writing: prose before tables, status badges, and abstracts that keep the report numbers."""

from __future__ import annotations

import json

import pytest

from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.ai.report_writer import (
    ABSTRACT_PROMPT,
    MAX_ABSTRACT_WORDS,
    abstract_and_title,
    narrate_report,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.research.reports import ReportBuilder

REPORT = "# Cells\n\nThe positive Grassmannian Gr(2, 4) has 33 cells.\n"


def _abstract(text: str, title: str = "Cells of Gr(2, 4)") -> str:
    return json.dumps({"title": title, "abstract": text})


def _census_record():
    config = ExperimentConfig(name="census", task="cell_census", parameters={"k": 2, "n": 4})
    return ExperimentRunner(config).run()


def test_the_abstract_keeps_the_numbers_of_the_report_and_is_verified():
    result = abstract_and_title(REPORT, client=mock_client([_abstract("The census counts 33 cells.")]))
    assert result.text == "The census counts 33 cells."
    assert result.data == {"title": "Cells of Gr(2, 4)", "abstract": "The census counts 33 cells."}
    assert result.label is Label.VERIFIED
    assert result.feature == "AI37"


def test_an_invented_number_in_the_abstract_is_downgraded_to_unverified():
    result = abstract_and_title(REPORT, client=mock_client([_abstract("The census counts 999 cells.")]))
    assert result.label is Label.UNVERIFIED
    assert result.data["abstract"] == "The census counts 999 cells."


def test_an_abstract_longer_than_the_limit_is_cut_with_a_warning():
    long_text = " ".join(["word"] * (MAX_ABSTRACT_WORDS + 50))
    result = abstract_and_title(REPORT, client=mock_client([_abstract(long_text)]))
    assert len(result.text.split()) == MAX_ABSTRACT_WORDS
    assert any("cut" in warning for warning in result.warnings)


def test_the_prompt_asks_for_a_title_and_an_abstract_in_json():
    client = mock_client([_abstract("A short abstract about 33 cells.")])
    abstract_and_title(REPORT, client=client)
    messages = client.responder.calls[-1]["messages"]
    text = next(m.content for m in reversed(messages) if m.role == "user")
    assert "title and an abstract" in text
    assert ABSTRACT_PROMPT.name == "report-abstract"


def test_an_empty_report_is_refused():
    with pytest.raises(ValidationError):
        abstract_and_title("   ", client=mock_client([]))


def test_prose_comes_before_the_table_and_ends_with_its_status_badge():
    prose = "The census run finished, and its f-vector is recorded below."
    report = narrate_report([_census_record()], client=mock_client([prose]))
    assert isinstance(report, ReportBuilder)
    assert report.title == "Experiment report"
    markdown = report.render_markdown()
    badge = Label.VERIFIED.status_line
    assert markdown.index(prose) < markdown.index(badge) < markdown.index("cell_census")


def test_a_prose_section_that_invents_a_number_is_badged_unverified():
    report = narrate_report([_census_record()], client=mock_client(["The census found 999 cells."]))
    markdown = report.render_markdown()
    assert Label.UNVERIFIED.status_line in markdown
    assert "999" in markdown


def test_a_builder_gets_an_overview_section_with_its_badge():
    builder = ReportBuilder("Two equations")
    builder.add_section("Setting", "The positive Grassmannian Gr(2, 4).")
    returned = narrate_report(builder, client=mock_client([_abstract("An overview of the setting.")]))
    assert returned is builder
    markdown = builder.render_markdown()
    assert "Overview" in markdown
    assert markdown.index("An overview of the setting.") < markdown.index(Label.VERIFIED.status_line)


def test_no_records_and_no_builder_is_refused():
    with pytest.raises(ValidationError):
        narrate_report([], client=mock_client([]))
