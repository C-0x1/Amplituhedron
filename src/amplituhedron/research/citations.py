"""Citations: BibTeX entries, in-text citations, formatted reference lines and Markdown bibliographies."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.references import Reference, get_reference, load_references

__all__ = ["bibliography_markdown", "cite", "export_bibtex", "format_reference", "to_bibtex"]
__features__ = ("R49",)

_BIBTEX_SPECIAL = {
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
_STYLES_CITE = ("short", "latex")
_STYLES_FORMAT = ("apa", "plain")


def _escape(text: str) -> str:
    return "".join(_BIBTEX_SPECIAL.get(ch, ch) for ch in text)


def _surname(name: str) -> str:
    return name.split()[-1] if name.split() else name


def _is_preprint(ref: Reference) -> bool:
    venue = ref.venue.lower()
    return "preprint" in venue or "arxiv" in venue or venue.strip() in ("", "book")


def to_bibtex(ref: Reference) -> str:
    """One BibTeX entry: ``@misc`` with an ``eprint`` field for preprints, ``@article`` for journals.

    Examples
    --------
    >>> entry = to_bibtex(get_reference("Postnikov2006"))
    >>> entry.startswith("@misc{Postnikov2006,"), "eprint = {math/0609764}" in entry
    (True, True)
    """
    kind = "misc" if _is_preprint(ref) else "article"
    fields = [
        ("author", " and ".join(ref.authors)),
        ("title", "{" + ref.title + "}"),
        ("year", str(ref.year)),
    ]
    if kind == "article":
        fields.append(("journal", ref.venue))
    elif ref.venue:
        fields.append(("note", ref.venue))
    if ref.arxiv:
        fields += [
            ("eprint", ref.arxiv),
            ("archivePrefix", "arXiv"),
            ("url", f"https://arxiv.org/abs/{ref.arxiv}"),
        ]
    if ref.doi:
        fields.append(("doi", ref.doi))
    verbatim = ("title", "url", "doi")
    body = ",\n".join(
        f"  {name} = {{{value if name in verbatim else _escape(value)}}}" for name, value in fields
    )
    return f"@{kind}{{{ref.key},\n{body}\n}}"


def export_bibtex(keys: Sequence[str] | None = None, path: str | Path | None = None) -> str:
    """BibTeX text of the given keys (all references by default); also written to ``path`` when given.

    Raises
    ------
    ValidationError
        If a key is unknown.

    Examples
    --------
    >>> text = export_bibtex(["Gale1963"])
    >>> text.count("@")
    1
    """
    refs = [get_reference(k) for k in keys] if keys is not None else list(load_references())
    text = "\n\n".join(to_bibtex(ref) for ref in refs) + "\n"
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return text


def cite(key: str, style: str = "short") -> str:
    r"""An in-text citation such as ``Postnikov (2006)``, or a LaTeX ``\cite`` command.

    Parameters
    ----------
    key
        Reference key.
    style
        ``"short"`` for author-year text, ``"latex"`` for a ``\cite`` command.

    Raises
    ------
    ValidationError
        If the key or the style is unknown.

    Examples
    --------
    >>> cite("Postnikov2006")
    'Postnikov (2006)'
    >>> cite("Postnikov2006", style="latex")
    '\\cite{Postnikov2006}'
    """
    ref = get_reference(key)
    if style == "latex":
        return f"\\cite{{{ref.key}}}"
    if style != "short":
        raise ValidationError(f"unknown citation style {style!r}; choose from {_STYLES_CITE}")
    names = [_surname(a) for a in ref.authors]
    if len(names) == 1:
        who = names[0]
    elif len(names) == 2:
        who = f"{names[0]} and {names[1]}"
    else:
        who = f"{names[0]} et al."
    return f"{who} ({ref.year})"


def _joined_authors(names: Sequence[str], joiner: str) -> str:
    if len(names) <= 2:
        return f" {joiner} ".join(names)
    return ", ".join(names[:-1]) + f", {joiner} {names[-1]}"


def format_reference(ref: Reference, style: str = "apa") -> str:
    """A reference line in APA-like (``"apa"``) or plain (``"plain"``) style.

    Examples
    --------
    >>> format_reference(get_reference("Postnikov2006"), style="plain")
    'A. Postnikov, "Total positivity, Grassmannians, and networks," preprint, 2006. arXiv:math/0609764.'
    """
    if style not in _STYLES_FORMAT:
        raise ValidationError(f"unknown format style {style!r}; choose from {_STYLES_FORMAT}")
    arxiv = f" arXiv:{ref.arxiv}." if ref.arxiv else ""
    doi = f" https://doi.org/{ref.doi}." if ref.doi else ""
    if style == "plain":
        authors = ", ".join(ref.authors)
        return f'{authors}, "{ref.title}," {ref.venue}, {ref.year}.{arxiv}{doi}'
    authors = _joined_authors(ref.authors, "&")
    return f"{authors} ({ref.year}). {ref.title}. {ref.venue}.{arxiv}{doi}"


def bibliography_markdown(keys: Sequence[str]) -> str:
    """A Markdown list of formatted references for the given keys, one bullet each.

    Examples
    --------
    >>> bibliography_markdown(["Gale1963"]).startswith("- ")
    True
    """
    lines = [f"- `{key}`: {format_reference(get_reference(key))}" for key in keys]
    return "\n".join(lines) + "\n" if lines else ""
