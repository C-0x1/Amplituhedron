r"""Reports: self-contained Markdown, HTML and LaTeX documents, with a status table and an appendix.

Every statement in a report carries a status: ``theorem`` (proved, or a catalogued identity), ``exact``
(an exact computation), ``numerical`` (floating or sampled evidence) or ``conjecture``. Unlabelled equations
are recorded as conjectures, so a report never upgrades a claim by omission. The status table groups the
statements by these four labels, and every report ends with an appendix that records the environment and
the configuration hashes of the experiments it includes.

Examples
--------
>>> report = ReportBuilder("Cells of Gr(1, n)")
>>> report.add_equation("\\#\\text{cells}(1, n) = 2^n - 1", status="exact", label="gr1")
>>> "Status of statements" in report.render_markdown()
True
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.reproducibility import capture_environment
from amplituhedron.research.citations import format_reference
from amplituhedron.research.references import get_reference
from amplituhedron.research.report_formats import STATUS_LABELS, render_html, render_latex
from amplituhedron.research.theorems import get_statement

__all__ = ["ReportBuilder", "report_from_experiments"]
__features__ = ("R48",)


def _md_cell(text: str) -> str:
    return text.replace("|", r"\|").replace("\n", " ")


class ReportBuilder:
    """Collects sections, statements and experiments, then renders them in one of three formats.

    Parameters
    ----------
    title:
        The report title, used in every format.

    Examples
    --------
    >>> report = ReportBuilder("Two equations")
    >>> report.add_section("Setting", "Positive Grassmannian of rank one.")
    >>> report.add_equation("x = 1", status="exact", label="trivial")
    >>> report.render_markdown().count("$$")
    2
    """

    def __init__(self, title: str) -> None:
        if not title.strip():
            raise ValidationError("a report needs a title")
        self.title = title.strip()
        self._blocks: list[tuple[str, dict[str, Any]]] = []
        self._statements: list[tuple[str, str, str]] = []
        self._references: list[str] = []
        self._config_hashes: list[tuple[str, str]] = []

    def _add_references(self, keys: Iterable[str]) -> None:
        for key in keys:
            get_reference(key)
            if key not in self._references:
                self._references.append(key)

    def add_section(self, title: str, markdown: str = "") -> None:
        """A titled section whose body is plain paragraphs (blank lines separate them)."""
        if not title.strip():
            raise ValidationError("a section needs a title")
        self._blocks.append(("section", {"title": title.strip(), "body": markdown.strip()}))

    def add_definition(self, statement_id: str) -> None:
        """A definition from the theorem catalogue, with its references.

        Raises
        ------
        ValidationError
            If the identifier is unknown or names something other than a definition.
        """
        statement = get_statement(statement_id)
        if statement.kind != "definition":
            raise ValidationError(f"{statement_id!r} is a {statement.kind}, not a definition")
        self._add_references(statement.references)
        self._blocks.append(
            (
                "definition",
                {
                    "name": statement.name,
                    "text": statement.statement,
                    "references": list(statement.references),
                },
            )
        )

    def add_equation(self, latex: str, status: str = "conjecture", label: str | None = None) -> None:
        """A displayed equation with a status label; unlabelled equations count as conjectures.

        Raises
        ------
        ValidationError
            If the LaTeX is empty or the status is not one of the four labels.
        """
        if status not in STATUS_LABELS:
            raise ValidationError(f"status must be one of {tuple(STATUS_LABELS)}, got {status!r}")
        if not latex.strip():
            raise ValidationError("an equation needs LaTeX source")
        self._blocks.append(("equation", {"latex": latex.strip(), "label": label or ""}))
        self._statements.append((status, label or latex.strip(), "equation in this report"))

    def add_table(self, rows: Sequence[Sequence[object]]) -> None:
        """A table whose first row is the header. Every row must have the same length.

        Raises
        ------
        ValidationError
            If there are no rows or the rows have different lengths.
        """
        if not rows:
            raise ValidationError("a table needs at least a header row")
        cells = [[str(cell) for cell in row] for row in rows]
        if len({len(row) for row in cells}) != 1:
            raise ValidationError("all table rows must have the same number of cells")
        self._blocks.append(("table", {"rows": cells}))

    def add_figure(self, path: str | Path, caption: str) -> None:
        """A figure file referenced by path; the file must exist when it is added.

        Raises
        ------
        ValidationError
            If the file does not exist.
        """
        location = Path(path)
        if not location.is_file():
            raise ValidationError(f"figure file {str(location)!r} does not exist")
        self._blocks.append(("figure", {"path": str(location), "caption": caption.strip()}))

    def add_experiment(self, record: Any, status: str = "numerical") -> None:
        """An experiment record: its parameters, outputs, validation and environment.

        ``record`` is an :class:`~amplituhedron.experiments.runner.ExperimentRecord` or its dictionary form.

        Raises
        ------
        ValidationError
            If the status is not one of the four labels or the record is malformed.
        """
        if status not in STATUS_LABELS:
            raise ValidationError(f"status must be one of {tuple(STATUS_LABELS)}, got {status!r}")
        data = record.to_dict() if hasattr(record, "to_dict") else dict(record)
        config = ExperimentConfig.from_dict(data["config"])
        digest = config.config_hash()
        self._config_hashes.append((config.name, digest))
        self._blocks.append(
            (
                "experiment",
                {
                    "name": config.name,
                    "id": str(data.get("id", "")),
                    "task": config.task,
                    "parameters": dict(config.parameters),
                    "outputs": dict(data.get("outputs") or {}),
                    "validation": data.get("validation"),
                    "environment": dict(data.get("environment") or {}),
                    "hash": digest,
                    "status": status,
                },
            )
        )
        self._statements.append(
            (status, f"experiment {config.name} ({config.task})", f"run {data.get('id', '')}")
        )

    def add_references(self, keys: Iterable[str]) -> None:
        """Cite keys from the reference database; unknown keys are refused.

        Raises
        ------
        ValidationError
            If a key is not in the database.
        """
        self._add_references(keys)

    def _status_rows(self) -> list[tuple[str, str, str]]:
        ordered: list[tuple[str, str, str]] = []
        for label in STATUS_LABELS:
            ordered += [row for row in self._statements if row[0] == label]
        return ordered

    def _appendix(self) -> dict[str, Any]:
        config = get_config()
        environment = capture_environment(config.precision_digits, config.seed)
        environment["experiment_config_hashes"] = {name: digest for name, digest in self._config_hashes}
        return environment

    def render_markdown(self) -> str:
        """The report as Markdown."""
        out = [f"# {self.title}", ""]
        for kind, data in self._blocks:
            out += self._markdown_block(kind, data)
        out += ["## Status of statements", "", "| Status | Statement | Source |", "| --- | --- | --- |"]
        rows = self._status_rows()
        out += [f"| {_md_cell(s)} | {_md_cell(t)} | {_md_cell(src)} |" for s, t, src in rows] or [
            "| none | | |"
        ]
        out += [
            "",
            "Evidence is not proof: numerical and conjectural rows are supported by finite checks only.",
            "",
        ]
        if self._references:
            out += ["## References", ""] + [
                f"- {format_reference(get_reference(k))}" for k in self._references
            ]
            out.append("")
        out += ["## Reproducibility appendix", ""]
        out += [f"- **{key}:** {value}" for key, value in self._appendix().items()]
        return "\n".join(out).rstrip() + "\n"

    def _markdown_block(self, kind: str, data: dict[str, Any]) -> list[str]:
        if kind == "section":
            return (
                [f"## {data['title']}", "", data["body"], ""] if data["body"] else [f"## {data['title']}", ""]
            )
        if kind == "definition":
            refs = ", ".join(data["references"]) or "none"
            return [f"### Definition: {data['name']}", "", data["text"], "", f"References: {refs}", ""]
        if kind == "equation":
            return [f"$$\n{data['latex']}\n$$", ""]
        if kind == "table":
            rows = data["rows"]
            lines = ["| " + " | ".join(_md_cell(c) for c in rows[0]) + " |"]
            lines.append("| " + " | ".join("---" for _ in rows[0]) + " |")
            lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in rows[1:]]
            return [*lines, ""]
        if kind == "figure":
            return [f"![{data['caption']}]({data['path']})", f"*{data['caption']}*", ""]
        return [
            f"### Experiment: {data['name']} ({data['task']})",
            "",
            f"- **Run:** {data['id']}",
            f"- **Status:** {data['status']}",
            f"- **Configuration hash:** `{data['hash']}`",
            f"- **Parameters:** {data['parameters']}",
            f"- **Outputs:** {data['outputs']}",
            f"- **Validation:** {data['validation']}",
            "",
        ]

    def _reference_lines(self) -> list[str]:
        return [format_reference(get_reference(key)) for key in self._references]

    def render_html(self) -> str:
        """A self-contained HTML page with inline brand CSS; MathJax is loaded from a CDN link."""
        return render_html(
            self.title, self._blocks, self._status_rows(), self._reference_lines(), self._appendix()
        )

    def render_latex(self) -> str:
        """A LaTeX article with the same content, a status table and the appendix."""
        return render_latex(
            self.title, self._blocks, self._status_rows(), self._reference_lines(), self._appendix()
        )

    def save(self, path: str | Path) -> Path:
        """Write the report; the format comes from the suffix (``.md``, ``.html`` or ``.tex``).

        Raises
        ------
        ValidationError
            If the suffix is not one of the three formats.
        """
        target = Path(path)
        renderers = {
            ".md": self.render_markdown,
            ".markdown": self.render_markdown,
            ".html": self.render_html,
            ".htm": self.render_html,
            ".tex": self.render_latex,
        }
        if target.suffix.lower() not in renderers:
            raise ValidationError(f"report suffix must be one of {sorted(renderers)}, got {target.suffix!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(renderers[target.suffix.lower()](), encoding="utf-8")
        return target


def report_from_experiments(records: Iterable[Any], title: str) -> ReportBuilder:
    """A report with one experiment section per record, each carrying its configuration hash.

    Raises
    ------
    ValidationError
        If the title is empty or a record is malformed.
    """
    report = ReportBuilder(title)
    report.add_section("Experiments", "Each run below is identified by its configuration hash.")
    for record in records:
        report.add_experiment(record)
    return report
