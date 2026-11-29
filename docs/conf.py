"""Sphinx configuration for the Amplituhedron documentation."""

import json
from pathlib import Path

import amplituhedron
from amplituhedron.core.features import feature_status

project = "Amplituhedron"
author = "The Amplituhedron Authors"
copyright = "2026, The Amplituhedron Authors"
release = amplituhedron.__version__
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinx_copybutton",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = "furo"
html_title = "Amplituhedron"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#1437C8",
        "color-brand-content": "#1F5BFF",
        "color-background-secondary": "#F2F7FF",
        "color-admonition-background": "#F2F7FF",
        "font-stack": "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif",
        "font-stack--monospace": "'JetBrains Mono', 'Fira Code', ui-monospace, Menlo, monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#79B4F5",
        "color-brand-content": "#4C8DFF",
        "color-background-primary": "#070F29",
        "color-background-secondary": "#0A1430",
        "color-admonition-background": "#0F1D45",
    },
}

DOCS = Path(__file__).resolve().parent


def _write_generated(app):
    """Write pages that are derived from the code base so they can never drift."""
    out = DOCS / "_generated"
    out.mkdir(exist_ok=True)
    rows = feature_status()
    done = sum(r["status"] == "implemented" for r in rows)
    lines = ["# Feature catalogue", "", f"**{done} of {len(rows)}** catalogue features are implemented.", ""]
    for kind, title in (("core", "Core features"), ("research", "Research features"), ("ai", "AI features")):
        lines += [
            f"## {title}",
            "",
            "| ID | Feature | Category | Status | Modules |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            if r["kind"] == kind:
                mods = ", ".join(f"`{m.removeprefix('amplituhedron.')}`" for m in r["modules"]) or "-"
                lines.append(f"| {r['id']} | {r['title']} | {r['category']} | {r['status']} | {mods} |")
        lines.append("")
    (out / "features.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = DOCS / "_static" / "figures" / "manifest.json"
    figures = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
    lines = [
        "# Figure gallery",
        "",
        "Every figure below is produced by `scripts/make_figures.py` from the library itself.",
        "",
    ]
    if not figures:
        lines.append("No figures have been generated yet.")
    for fig in figures:
        lines += [
            f"## {fig['title']}",
            "",
            f"![{fig['alt']}](../_static/figures/{fig['file']})",
            "",
            fig["caption"],
            "",
        ]
    (out / "gallery.md").write_text("\n".join(lines), encoding="utf-8")


def setup(app):
    app.connect("builder-inited", _write_generated)
    return {"parallel_read_safe": True}
