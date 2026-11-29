"""BibTeX entries, in-text citations, formatted references and Markdown bibliographies."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.citations import (
    bibliography_markdown,
    cite,
    export_bibtex,
    format_reference,
    to_bibtex,
)
from amplituhedron.research.references import Reference, get_reference, load_references


def test_preprint_becomes_misc_with_eprint():
    entry = to_bibtex(get_reference("Postnikov2006"))
    assert entry.startswith("@misc{Postnikov2006,")
    assert "eprint = {math/0609764}" in entry
    assert "archivePrefix = {arXiv}" in entry
    assert "url = {https://arxiv.org/abs/math/0609764}" in entry


def test_journal_article_becomes_article_with_journal_field():
    entry = to_bibtex(get_reference("Gale1963"))
    assert entry.startswith("@article{Gale1963,")
    assert "journal = {" in entry and "eprint" not in entry


def test_every_entry_is_well_formed_bibtex():
    for ref in load_references():
        entry = to_bibtex(ref)
        assert entry.startswith(("@misc{", "@article{")), ref.key
        assert entry.endswith("\n}"), ref.key
        assert entry.count("{") == entry.count("}") or "\\{" in entry, ref.key


def test_special_characters_are_escaped_outside_titles_and_urls():
    ref = Reference("Esc2020", ("A. B",), "Rates & 100% of $x_1#", 2020, "Journal & Co", None, "10.1/abc", ())
    entry = to_bibtex(ref)
    assert r"Rates & 100% of $x_1#" in entry  # the title is kept verbatim inside braces
    assert r"journal = {Journal \& Co}" in entry


def test_export_writes_selected_keys_to_a_file(tmp_path):
    target = tmp_path / "out" / "refs.bib"
    text = export_bibtex(["Postnikov2006", "Gale1963"], path=target)
    assert target.read_text(encoding="utf-8") == text
    assert text.count("@") == 2
    assert export_bibtex(["Gale1963"]).count("@") == 1
    everything = export_bibtex()
    assert everything.count("@") == len(load_references())


def test_export_refuses_unknown_keys():
    with pytest.raises(ValidationError, match="no reference"):
        export_bibtex(["Missing9999"])


def test_in_text_citations_for_one_two_and_many_authors():
    assert cite("Postnikov2006") == "Postnikov (2006)"
    assert cite("ArkaniHamedTrnka2014") == "Arkani-Hamed and Trnka (2014)"
    assert cite("ArkaniHamedThomasTrnka2018") == "Arkani-Hamed et al. (2018)"
    assert cite("Postnikov2006", style="latex") == r"\cite{Postnikov2006}"


def test_citation_style_is_checked():
    with pytest.raises(ValidationError, match="unknown citation style"):
        cite("Postnikov2006", style="chicago")


def test_formatted_references_in_both_styles():
    ref = get_reference("Postnikov2006")
    plain = format_reference(ref, style="plain")
    assert plain.startswith("A. Postnikov, ") and "arXiv:math/0609764." in plain
    apa = format_reference(get_reference("ArkaniHamedTrnka2014"))
    assert "(2014)" in apa and "1312.2007" in apa
    with pytest.raises(ValidationError, match="unknown format style"):
        format_reference(ref, style="mla")


def test_doi_is_shown_when_present():
    apa = format_reference(get_reference("Lukowski2019"))
    assert "https://doi.org/10.4171/AIHPD/124" in apa


def test_markdown_bibliography_has_one_bullet_per_key():
    text = bibliography_markdown(["Postnikov2006", "Gale1963"])
    lines = text.splitlines()
    assert len(lines) == 2 and all(line.startswith("- `") for line in lines)
    assert bibliography_markdown([]) == ""
