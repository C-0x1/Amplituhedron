r"""HTML and LaTeX renderers for reports, built from plain report data.

The functions take the same data a :class:`~amplituhedron.research.reports.ReportBuilder` holds: the blocks,
the status rows, the formatted reference lines and the appendix. The HTML page is self-contained, with inline
brand CSS, and loads MathJax from a CDN link only. The LaTeX article uses booktabs tables.

Examples
--------
>>> _tex("A & B_1")
'A \\& B\\_1'
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["STATUS_LABELS", "render_html", "render_latex"]
__features__ = ()

STATUS_LABELS: dict[str, str] = {
    "theorem": "Theorems",
    "exact": "Exact computations",
    "numerical": "Numerical evidence",
    "conjecture": "Conjectures",
}
_MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
_BRAND_CSS = """
body { font-family: "Source Serif 4", Georgia, serif; color: #0A1430; background: #F7FAFF;
       max-width: 52rem; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.55; }
h1 { color: #0F2A6B; border-bottom: 4px solid #1F5BFF; padding-bottom: .3rem; }
h2 { color: #1437C8; margin-top: 2.2rem; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; background: #FFFFFF; }
th { background: #EAF6FF; color: #0F2A6B; text-align: left; }
th, td { border: 1px solid #79B4F5; padding: .4rem .6rem; vertical-align: top; }
.tag { display: inline-block; padding: .05rem .5rem; border-radius: 999px; color: #FFFFFF;
       font-family: "Inter", system-ui, sans-serif; font-size: .85rem; }
.theorem { background: #1437C8; } .exact { background: #1F5BFF; }
.numerical { background: #22D3EE; color: #040B24; } .conjecture { background: #E8513A; }
.equation { background: #EAF6FF; border-left: 4px solid #4C8DFF; padding: .6rem 1rem; overflow-x: auto; }
figure { margin: 1.2rem 0; } figcaption { color: #0F2A6B; font-style: italic; }
.appendix { border-top: 2px solid #0F2A6B; margin-top: 2.5rem; font-size: .92rem; }
"""
_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

Blocks = Sequence[tuple[str, Mapping[str, Any]]]


def _tex(text: str) -> str:
    return "".join(_TEX_SPECIAL.get(ch, ch) for ch in text)


def _html_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _html_block(kind: str, data: Mapping[str, Any]) -> str:
    if kind == "section":
        paragraphs = "".join(f"<p>{html.escape(p)}</p>" for p in data["body"].split("\n\n") if p.strip())
        return f"<h2>{html.escape(data['title'])}</h2>{paragraphs}"
    if kind == "definition":
        refs = html.escape(", ".join(data["references"]) or "none")
        return (
            f"<h3>Definition: {html.escape(data['name'])}</h3><p>{html.escape(data['text'])}</p>"
            f"<p>References: {refs}</p>"
        )
    if kind == "equation":
        latex = html.escape(data["latex"], quote=False)
        return f'<div class="equation">\\[{latex}\\]</div>'
    if kind == "table":
        rows = data["rows"]
        return _html_table(rows[0], rows[1:])
    if kind == "figure":
        caption = html.escape(data["caption"])
        src = html.escape(data["path"])
        return f'<figure><img src="{src}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
    pill = f'<span class="tag {data["status"]}">{html.escape(STATUS_LABELS[data["status"]])}</span>'
    return (
        f"<h3>Experiment: {html.escape(data['name'])} {pill}</h3>"
        f"<ul><li>Run: {html.escape(data['id'])}</li>"
        f"<li>Configuration hash: <code>{html.escape(data['hash'])}</code></li>"
        f"<li>Parameters: {html.escape(str(data['parameters']))}</li>"
        f"<li>Outputs: {html.escape(str(data['outputs']))}</li>"
        f"<li>Validation: {html.escape(str(data['validation']))}</li></ul>"
    )


def render_html(
    title: str,
    blocks: Blocks,
    status_rows: Sequence[tuple[str, str, str]],
    reference_lines: Sequence[str],
    appendix: Mapping[str, Any],
) -> str:
    """A self-contained HTML page with inline brand CSS and MathJax loaded from the CDN."""
    body: list[str] = [f"<h1>{html.escape(title)}</h1>"]
    body += [_html_block(kind, data) for kind, data in blocks]
    rows = [list(row) for row in status_rows] or [["none", "", ""]]
    body.append("<h2>Status of statements</h2>" + _html_table(["Status", "Statement", "Source"], rows))
    body.append("<p>Evidence is not proof: numerical and conjectural rows rest on finite checks only.</p>")
    if reference_lines:
        items = "".join(f"<li>{html.escape(line)}</li>" for line in reference_lines)
        body.append(f"<h2>References</h2><ul>{items}</ul>")
    items = "".join(
        f"<li><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</li>" for k, v in appendix.items()
    )
    body.append(f'<section class="appendix"><h2>Reproducibility appendix</h2><ul>{items}</ul></section>')
    mathjax_config = 'window.MathJax = {tex: {displayMath: [["\\\\[", "\\\\]"]]}};'
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<script>{mathjax_config}</script>\n"
        f'<script async src="{_MATHJAX}"></script>\n'
        f"<style>{_BRAND_CSS}</style>\n</head>\n<body>\n" + "\n".join(body) + "\n</body>\n</html>\n"
    )


def _latex_block(kind: str, data: Mapping[str, Any]) -> list[str]:
    if kind == "section":
        return [f"\\section{{{_tex(data['title'])}}}", _tex(data["body"]), ""]
    if kind == "definition":
        refs = _tex(", ".join(data["references"]) or "none")
        return [
            f"\\subsection*{{Definition: {_tex(data['name'])}}}",
            _tex(data["text"]),
            f"References: {refs}",
            "",
        ]
    if kind == "equation":
        return [r"\[", data["latex"], r"\]", ""]
    if kind == "table":
        rows = data["rows"]
        spec = "l" * len(rows[0])
        lines = [f"\\begin{{tabular}}{{{spec}}}", r"\toprule"]
        lines.append(" & ".join(_tex(c) for c in rows[0]) + r" \\")
        lines.append(r"\midrule")
        lines += [" & ".join(_tex(c) for c in row) + r" \\" for row in rows[1:]]
        return [*lines, r"\bottomrule", r"\end{tabular}", ""]
    if kind == "figure":
        return [
            r"\begin{figure}[h]",
            f"\\includegraphics[width=\\linewidth]{{{data['path']}}}",
            f"\\caption{{{_tex(data['caption'])}}}",
            r"\end{figure}",
            "",
        ]
    return [
        f"\\subsection*{{Experiment: {_tex(data['name'])}}}",
        f"Configuration hash: \\texttt{{{_tex(data['hash'])}}}; status {_tex(data['status'])}.",
        "",
    ]


def render_latex(
    title: str,
    blocks: Blocks,
    status_rows: Sequence[tuple[str, str, str]],
    reference_lines: Sequence[str],
    appendix: Mapping[str, Any],
) -> str:
    """A LaTeX article with the same content, a booktabs status table and the appendix."""
    out = [
        r"\documentclass[11pt]{article}",
        r"\usepackage{amsmath,booktabs,graphicx,hyperref}",
        f"\\title{{{_tex(title)}}}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
    ]
    for kind, data in blocks:
        out += _latex_block(kind, data)
    out += [r"\section*{Status of statements}", r"\begin{tabular}{lll}", r"\toprule"]
    out.append(r"Status & Statement & Source \\")
    out.append(r"\midrule")
    rows = status_rows or [("none", "", "")]
    out += [f"{_tex(s)} & {_tex(t)} & {_tex(src)} \\\\" for s, t, src in rows]
    out += [r"\bottomrule", r"\end{tabular}", ""]
    if reference_lines:
        out += [r"\section*{References}", r"\begin{itemize}"]
        out += [f"\\item {_tex(line)}" for line in reference_lines]
        out += [r"\end{itemize}"]
    out += [r"\section*{Reproducibility appendix}", r"\begin{itemize}"]
    out += [f"\\item {_tex(str(k))}: {_tex(str(v))}" for k, v in appendix.items()]
    out += [r"\end{itemize}", r"\end{document}"]
    return "\n".join(out) + "\n"
