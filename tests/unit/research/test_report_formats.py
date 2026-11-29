"""Report formats: HTML and LaTeX documents built from plain report data."""

from __future__ import annotations

import re

from amplituhedron.research.report_formats import STATUS_LABELS, render_html, render_latex

APPENDIX = {"python": "3.13", "seed": 7}


def test_html_with_no_content_still_has_status_table_and_appendix():
    page = render_html("Empty & Plain", [], [], [], APPENDIX)
    assert "<title>Empty &amp; Plain</title>" in page
    assert "<td>none</td>" in page
    assert "Reproducibility appendix" in page
    assert "<strong>seed:</strong> 7" in page


def test_html_renders_each_block_kind_and_escapes_text():
    blocks = [
        ("section", {"title": "A <b>", "body": "one\n\ntwo"}),
        ("definition", {"name": "Cell", "text": "x < y", "references": ["Postnikov2006"]}),
        ("equation", {"latex": r"a < b \\ c", "label": ""}),
        ("table", {"rows": [["h1", "h2"], ["1", "2"]]}),
        ("figure", {"path": "fig.png", "caption": "A & B"}),
        (
            "experiment",
            {
                "name": "run",
                "id": "r1",
                "task": "cell_census",
                "parameters": {"k": 2},
                "outputs": {},
                "validation": None,
                "environment": {},
                "hash": "abc",
                "status": "exact",
            },
        ),
    ]
    rows = [("exact", "statement", "source")]
    page = render_html("T", blocks, rows, ["Postnikov, A. (2006). Title."], APPENDIX)
    assert "<h2>A &lt;b&gt;</h2>" in page
    assert "<p>one</p><p>two</p>" in page
    assert "x &lt; y" in page
    assert r"\[a &lt; b \\ c\]" in page
    assert "<td>h1</td>" not in page and "<th>h1</th>" in page
    assert 'alt="A &amp; B"' in page
    assert f'class="tag exact">{STATUS_LABELS["exact"]}' in page
    assert "Postnikov, A. (2006). Title." in page


def test_html_loads_mathjax_only_from_the_cdn():
    page = render_html("T", [], [], [], APPENDIX)
    urls = set(re.findall(r"https?://[^\s\"')]+", page))
    assert urls == {"https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"}


def test_latex_escapes_special_characters_in_titles_and_text():
    latex = render_latex(
        "Cells & Signs_1 #50%", [("section", {"title": "A {b}", "body": "x^2 ~ y"})], [], [], APPENDIX
    )
    assert r"\title{Cells \& Signs\_1 \#50\%}" in latex
    assert r"\section{A \{b\}}" in latex
    assert r"x\textasciicircum{}2 \textasciitilde{} y" in latex


def test_latex_tables_use_booktabs_and_status_rows_are_present():
    blocks = [("table", {"rows": [["a", "b"], ["1", "2"]]})]
    latex = render_latex("T", blocks, [("theorem", "claim", "Postnikov2006")], ["Ref line"], APPENDIX)
    assert r"\begin{tabular}{ll}" in latex
    assert r"\toprule" in latex and r"\bottomrule" in latex
    assert "theorem & claim & Postnikov2006" in latex
    assert r"\item Ref line" in latex
    assert latex.rstrip().endswith(r"\end{document}")


def test_latex_figure_block_uses_includegraphics():
    blocks = [("figure", {"path": "plots/cells.png", "caption": "Cells"})]
    latex = render_latex("T", blocks, [], [], APPENDIX)
    assert r"\includegraphics[width=\linewidth]{plots/cells.png}" in latex
    assert r"\caption{Cells}" in latex
