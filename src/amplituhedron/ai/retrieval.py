"""Keyword retrieval over the laboratory's own knowledge: references, statements, features and API.

Retrieval grounds assistant answers in material that ships with the package and can be checked. The
ranking function is Okapi BM25, implemented here in plain Python and numpy, without a model and without
network access, so that the same query always returns the same passages in the same order.

Four corpora are built from the installed package:

* :func:`reference_documents`: the reference database (one document per citation key);
* :func:`statement_documents`: the catalogue of definitions, theorems and conjectures;
* :func:`feature_documents`: the feature catalogue;
* :func:`api_documents`: every public module, function and class with the first paragraph of its
  docstring, read from the source files without importing them.

:func:`docs_documents` adds the sections of a documentation folder, and :func:`default_index` returns a
cached index over the four built-in corpora.

Examples
--------
>>> index = BM25Index(reference_documents())
>>> index.search("plabic graphs networks", top_k=1)[0][0].id
'Postnikov2006'
>>> tokenize("Positroid cells of the Grassmannians")
['positroid', 'cell', 'grassmannian']
"""

from __future__ import annotations

import ast
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from amplituhedron._autoload import scan_literal
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.features import load_catalog, package_root
from amplituhedron.research.references import load_references
from amplituhedron.research.theorems import load_statements

__all__ = [
    "BM25Index",
    "Document",
    "api_documents",
    "default_index",
    "docs_documents",
    "feature_documents",
    "reference_documents",
    "statement_documents",
    "tokenize",
]

__features__ = ("AI19",)

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_STOPWORD_TEXT = (
    "a an and are as at be by can could did do does for from has have how in into is it its many much of on "
    "or should than that the their then there this to was were what when where which who why will with would"
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())
_IRREGULAR = {
    "amplituhedra": "amplituhedron",
    "indices": "index",
    "matrices": "matrix",
    "polyhedra": "polyhedron",
    "simplices": "simplex",
    "vertices": "vertex",
}
_TITLE_WEIGHT = 2
_SKIPPED_FOLDERS = frozenset({"_build", "_generated", "_static", "_templates", "__pycache__"})


@dataclass(frozen=True)
class Document:
    """One retrievable passage.

    Parameters
    ----------
    id
        Unique key; answers cite it in square brackets.
    title
        Short heading; its words count twice in the ranking.
    text
        The passage.
    kind
        ``"reference"``, ``"statement"``, ``"feature"``, ``"api"`` or ``"docs"``.
    meta
        Further fields such as the year of a reference or the module of a function.
    """

    id: str
    title: str
    text: str
    kind: str
    meta: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


def tokenize(text: str) -> list[str]:
    """Split a text into lower-case search terms.

    Accents are removed, camel-case words and letter-digit boundaries are split, common function words and
    single letters are dropped, and plurals are reduced to the singular by a few fixed rules.

    Examples
    --------
    >>> tokenize("ArkaniHamedTrnka2014: the BCFW cells")
    ['arkani', 'hamed', 'trnka', '2014', 'bcfw', 'cell']
    >>> tokenize("Plücker matrices")
    ['plucker', 'matrix']
    """
    decomposed = unicodedata.normalize("NFKD", str(text))
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    terms = []
    for match in _WORD.finditer(plain):
        word = match.group(0).lower()
        if word in _STOPWORDS or (len(word) == 1 and not word.isdigit()):
            continue
        terms.append(_singular(word))
    return terms


class BM25Index:
    r"""An Okapi BM25 index over a fixed collection of documents.

    Parameters
    ----------
    documents
        The collection; identifiers must be unique.
    k1
        Term-frequency saturation; larger values let repeated terms count for more.
    b
        Length normalisation between 0 (none) and 1 (full).

    Notes
    -----
    The score of a document :math:`d` for a query :math:`q` is

    .. math::

        \sum_{t \in q} \ln\Bigl(1 + \frac{N - n_t + 1/2}{n_t + 1/2}\Bigr)
        \frac{f_{t,d}\,(k_1 + 1)}{f_{t,d} + k_1\,(1 - b + b\,|d| / \overline{|d|})},

    where :math:`N` is the number of documents, :math:`n_t` the number of documents that contain the term
    and :math:`f_{t,d}` its frequency in :math:`d`. Every term of the sum is non-negative.
    """

    def __init__(self, documents: Iterable[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents: tuple[Document, ...] = tuple(documents)
        if not all(isinstance(document, Document) for document in self.documents):
            raise ValidationError("a BM25 index is built from Document objects")
        identifiers = [document.id for document in self.documents]
        if len(set(identifiers)) != len(identifiers):
            repeated = sorted(key for key, count in Counter(identifiers).items() if count > 1)
            raise ValidationError(f"document ids must be unique; repeated: {repeated[:5]}")
        if k1 < 0 or not 0 <= b <= 1:
            raise ValidationError("BM25 needs k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = float(k1), float(b)
        self._by_id = {document.id: document for document in self.documents}
        counts = [_term_counts(document) for document in self.documents]
        self._lengths = np.array([sum(count.values()) for count in counts], dtype=float)
        self._average = float(self._lengths.mean()) if len(counts) and self._lengths.sum() else 1.0
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for position, count in enumerate(counts):
            for term, frequency in count.items():
                rows, frequencies = postings.setdefault(term, ([], []))
                rows.append(position)
                frequencies.append(frequency)
        self._postings = {
            term: (np.array(rows, dtype=int), np.array(frequencies, dtype=float))
            for term, (rows, frequencies) in postings.items()
        }

    def __len__(self) -> int:
        return len(self.documents)

    def __contains__(self, identifier: object) -> bool:
        return identifier in self._by_id

    def get(self, identifier: str) -> Document:
        """The document with the given id.

        Raises
        ------
        ValidationError
            If the index has no such document.
        """
        if identifier not in self._by_id:
            raise ValidationError(f"the index has no document {identifier!r}")
        return self._by_id[identifier]

    def scores(self, query: str) -> np.ndarray:
        """The BM25 score of every document for ``query``, in the order of :attr:`documents`."""
        total = np.zeros(len(self.documents))
        for term in dict.fromkeys(tokenize(query)):
            if term not in self._postings:
                continue
            rows, frequencies = self._postings[term]
            idf = math.log(1.0 + (len(self.documents) - len(rows) + 0.5) / (len(rows) + 0.5))
            norm = self.k1 * (1.0 - self.b + self.b * self._lengths[rows] / self._average)
            total[rows] += idf * frequencies * (self.k1 + 1.0) / (frequencies + norm)
        return total

    def search(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """The best ``top_k`` documents with a positive score, best first.

        Documents with equal scores are ordered by id, so the result is deterministic. A query that
        shares no term with any document returns an empty list.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValidationError(f"top_k must be a positive integer, got {top_k!r}")
        values = self.scores(query)
        hits = [(self.documents[i], float(values[i])) for i in np.flatnonzero(values > 0)]
        hits.sort(key=lambda hit: (-round(hit[1], 12), hit[0].id))
        return hits[:top_k]


def reference_documents() -> list[Document]:
    """One document per entry of the reference database; the id is the citation key."""
    documents = []
    for ref in load_references():
        parts = [", ".join(ref.authors) + ".", ref.title + ".", f"{ref.venue}, {ref.year}."]
        if ref.tags:
            parts.append("Topics: " + ", ".join(ref.tags) + ".")
        if ref.arxiv:
            parts.append(f"arXiv:{ref.arxiv}.")
        meta = {"year": ref.year, "arxiv": ref.arxiv, "doi": ref.doi, "tags": list(ref.tags)}
        documents.append(Document(ref.key, ref.title, " ".join(parts), "reference", meta))
    return documents


def statement_documents() -> list[Document]:
    """One document per definition, theorem, identity or conjecture of the statement catalogue."""
    documents = []
    for item in load_statements():
        parts = [f"{item.kind.capitalize()} (status: {item.status}).", item.statement]
        if item.conditions:
            parts.append(f"Conditions: {item.conditions}.")
        if item.references:
            parts.append("References: " + ", ".join(item.references) + ".")
        meta = {"kind": item.kind, "status": item.status, "references": list(item.references)}
        documents.append(Document(item.id, item.name, " ".join(parts), "statement", meta))
    return documents


def feature_documents() -> list[Document]:
    """One document per entry of the feature catalogue; the id is the feature id."""
    return [
        Document(
            f.id, f.title, f"{f.category}: {f.title}.", "feature", {"kind": f.kind, "category": f.category}
        )
        for f in load_catalog()
    ]


def api_documents() -> list[Document]:
    """One document per public module, function and class of the package.

    The text is the first paragraph of the docstring. The source files are parsed, not imported, so
    building the corpus has no side effects and needs no optional dependency.
    """
    return list(_api_documents())


def docs_documents(folder: str | Path) -> list[Document]:
    """One document per section of the Markdown and reStructuredText files below ``folder``.

    A Markdown file is split at its headings; the id of a section is the relative path, followed by
    ``#`` and the heading in lower case with hyphens. Build output and template folders are skipped.

    Raises
    ------
    ValidationError
        If the folder does not exist.
    """
    root = Path(folder)
    if not root.is_dir():
        raise ValidationError(f"the documentation folder {str(folder)!r} does not exist")
    documents: list[Document] = []
    taken: set[str] = set()
    paths = sorted(p for p in root.rglob("*") if p.suffix in (".md", ".rst") and p.is_file())
    for path in paths:
        relative = path.relative_to(root)
        if _SKIPPED_FOLDERS.intersection(relative.parts):
            continue
        name = relative.as_posix()
        for heading, body in _sections(path.read_text(encoding="utf-8")):
            if not body.strip():
                continue
            identifier = _unique(f"{name}#{_slug(heading)}" if heading else name, taken)
            documents.append(Document(identifier, heading or name, body.strip(), "docs", {"path": name}))
    return documents


@cache
def default_index() -> BM25Index:
    """The cached index over references, statements, features and the public API."""
    documents = [*reference_documents(), *statement_documents(), *feature_documents(), *api_documents()]
    return BM25Index(documents)


def _singular(word: str) -> str:
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _term_counts(document: Document) -> Counter[str]:
    """Term frequencies of a document; the words of the id and the title count twice."""
    counts = Counter(tokenize(document.text))
    for term in tokenize(f"{document.id} {document.title}"):
        counts[term] += _TITLE_WEIGHT
    return counts


def _first_paragraph(docstring: str | None) -> str:
    paragraph = (docstring or "").strip().split("\n\n")[0]
    return " ".join(paragraph.split())


@cache
def _api_documents() -> tuple[Document, ...]:
    root = package_root()
    documents: list[Document] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if path.name.startswith("_") or "__pycache__" in relative.parts:
            continue
        module = ".".join((root.name, *relative.with_suffix("").parts))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        summary = _first_paragraph(ast.get_docstring(tree))
        if summary:
            documents.append(Document(module, module, summary, "api", {"module": module, "object": "module"}))
        public = set(scan_literal(path, "__all__"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            summary = _first_paragraph(ast.get_docstring(node))
            if node.name not in public or not summary:
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            meta = {"module": module, "object": kind}
            documents.append(Document(f"{module}.{node.name}", node.name, summary, "api", meta))
    return tuple(documents)


def _sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown at its headings into ``(heading, body)`` pairs; code fences are left intact."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if match:
            sections.append((match.group(2), []))
        else:
            sections[-1][1].append(line)
    return [(heading, "\n".join(lines)) for heading, lines in sections]


def _slug(heading: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", heading.lower())) or "section"


def _unique(identifier: str, taken: set[str]) -> str:
    candidate, counter = identifier, 1
    while candidate in taken:
        counter += 1
        candidate = f"{identifier}-{counter}"
    taken.add(candidate)
    return candidate
