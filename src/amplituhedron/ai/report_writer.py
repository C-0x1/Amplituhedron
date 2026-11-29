"""Report writing: model-written prose sits before the code-generated tables it describes.

narrate_report adds one prose section before the table of each experiment record, so the reader
meets the words first and then the numbers the laboratory computed. Each prose section ends with the
status badge of its label. The prose is graded like any other answer, so a section whose prose
invents a number is badged UNVERIFIED. abstract_and_title asks the model for a title and an abstract
of at most 200 words, and keeps only an abstract whose numbers occur in the report.

Examples
--------
>>> MAX_ABSTRACT_WORDS
200
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.research.reports import ReportBuilder

__all__ = [
    "ABSTRACT_PROMPT",
    "ABSTRACT_SCHEMA",
    "MAX_ABSTRACT_WORDS",
    "REPORT_SECTION_PROMPT",
    "abstract_and_title",
    "narrate_report",
]
__features__ = ("AI37", "AI38")

MAX_ABSTRACT_WORDS = 200
"""The longest abstract that :func:`abstract_and_title` returns, in words."""

REPORT_SECTION_PROMPT = register_prompt(
    PromptTemplate(
        "report-section",
        "1",
        "Write one or two short sentences that introduce the run below in a report. Use only the numbers "
        "listed in the facts.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of the prose section of one run."""

ABSTRACT_PROMPT = register_prompt(
    PromptTemplate(
        "report-abstract",
        "1",
        "Write a title and an abstract of at most 200 words for the report below. "
        "Use only numbers that occur "
        "in the report. Reply with JSON that has the keys title and abstract.\n\nReport:\n{{report}}",
    )
)
"""The prompt template of :func:`abstract_and_title`."""

ABSTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "abstract": {"type": "string"}},
    "required": ["title", "abstract"],
}
"""The JSON Schema of the title and abstract."""

_SECTION_FEATURE = "AI38"
_ABSTRACT_FEATURE = "AI37"


def narrate_report(
    builder_or_records: ReportBuilder | Iterable[Any],
    client: SupportsComplete | None = None,
) -> ReportBuilder:
    """Add model-written prose around the tables of a report.

    Parameters
    ----------
    builder_or_records
        A :class:`~amplituhedron.research.reports.ReportBuilder`, to which an overview section is appended, or
        experiment records. For records, a new report is built with one prose section and one table
        per record.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    ReportBuilder
        The report, ready to render.

    Raises
    ------
    ValidationError
        If no records are given.
    """
    if isinstance(builder_or_records, ReportBuilder):
        report = builder_or_records
        overview = abstract_and_title(report.render_markdown(), client=client)
        report.add_section("Overview", f"{overview.text}\n\n{overview.label.status_line}")
        return report
    records = list(builder_or_records)
    if not records:
        raise ValidationError("narrate_report needs a report builder or at least one experiment record")
    report = ReportBuilder("Experiment report")
    for record in records:
        data = _as_dict(record)
        prose = _section_prose(data, client)
        run_id = str(data.get("id", ""))
        title = f"Run {run_id}" if run_id else "Run"
        report.add_section(title, f"{prose.text}\n\n{prose.label.status_line}")
        report.add_experiment(record)
    return report


def abstract_and_title(report_markdown: str, client: SupportsComplete | None = None) -> AIResult:
    """A title and an abstract of at most 200 words for a report written in Markdown.

    Parameters
    ----------
    report_markdown
        The report, as rendered by :meth:`~amplituhedron.research.reports.ReportBuilder.render_markdown`.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The abstract as ``text``; ``data`` holds ``title`` and ``abstract``. The abstract is cut to
        :data:`MAX_ABSTRACT_WORDS` words with a warning. A number that does not occur in the report
        lowers the label to UNVERIFIED.

    Raises
    ------
    ValidationError
        If the report is empty.
    """
    if not isinstance(report_markdown, str) or not report_markdown.strip():
        raise ValidationError("abstract_and_title needs the report as Markdown text")
    reply = run_copilot(
        _ABSTRACT_FEATURE,
        ABSTRACT_PROMPT.name,
        {"report": report_markdown},
        client=client,
        schema=ABSTRACT_SCHEMA,
        evidence=[{"name": "report", "arguments": {}, "result": report_markdown}],
    )
    data = reply.data or {}
    title = str(data.get("title", "")).strip()
    abstract = str(data.get("abstract", "")).strip()
    warnings = list(reply.warnings)
    words = abstract.split()
    if len(words) > MAX_ABSTRACT_WORDS:
        abstract = " ".join(words[:MAX_ABSTRACT_WORDS])
        warnings.append(f"the abstract was cut to {MAX_ABSTRACT_WORDS} words")
    return replace(reply, text=abstract, warnings=warnings, data={"title": title, "abstract": abstract})


def _as_dict(record: Any) -> dict[str, Any]:
    if hasattr(record, "to_dict") and callable(record.to_dict):
        data = record.to_dict()
    elif isinstance(record, Mapping):
        data = record
    else:
        raise ValidationError("a record must be an experiment record or a mapping")
    return dict(data)


def _section_prose(data: Mapping[str, Any], client: SupportsComplete | None) -> AIResult:
    config = data.get("config") or {}
    facts = [f"- run: {data.get('id', '')}", f"- task: {config.get('task', '')}"]
    for key, value in (data.get("outputs") or {}).items():
        facts.append(f"- output {key}: {value}")
    evidence = [
        {
            "name": "experiment_record",
            "arguments": {"id": str(data.get("id", ""))},
            "result": dict(data),
        }
    ]
    return run_copilot(
        _SECTION_FEATURE,
        REPORT_SECTION_PROMPT.name,
        {"facts": "\n".join(facts)},
        client=client,
        evidence=evidence,
    )
