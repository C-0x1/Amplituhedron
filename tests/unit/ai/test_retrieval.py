"""Retrieval: tokenising, BM25 ranking, deterministic ties and the built-in corpora."""

from __future__ import annotations

import math

import numpy as np
import pytest

from amplituhedron.ai.retrieval import (
    BM25Index,
    Document,
    api_documents,
    default_index,
    docs_documents,
    feature_documents,
    reference_documents,
    statement_documents,
    tokenize,
)
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.features import load_catalog
from amplituhedron.research.references import load_references
from amplituhedron.research.theorems import load_statements


def doc(identifier, text, title=""):
    return Document(identifier, title, text, "test")


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("Positroid cells of the Grassmannians", ["positroid", "cell", "grassmannian"]),
        ("ArkaniHamedTrnka2014", ["arkani", "hamed", "trnka", "2014"]),
        ("BCFW recursion for m = 4", ["bcfw", "recursion", "4"]),
        ("Plücker matrices and amplituhedra", ["plucker", "matrix", "amplituhedron"]),
        ("the class of basis is not plural", ["class", "basis", "not", "plural"]),
        ("How many cells does it have?", ["cell"]),
        ("BM25Index and count_cells", ["bm", "25", "index", "count", "cell"]),
        ("", []),
    ],
)
def test_tokenize(text, terms):
    assert tokenize(text) == terms


def test_bm25_ranks_the_postnikov_entry_first_for_plabic_graphs_networks():
    index = BM25Index(reference_documents())
    hits = index.search("plabic graphs networks")
    assert hits[0][0].id == "Postnikov2006"
    assert hits[0][1] > hits[1][1] > 0
    assert all(isinstance(score, float) for _, score in hits)
    assert len(hits) <= 5


def test_search_is_deterministic():
    first = BM25Index(reference_documents()).search("positive Grassmannian scattering amplitudes", top_k=10)
    second = BM25Index(reference_documents()).search("positive Grassmannian scattering amplitudes", top_k=10)
    assert [(document.id, score) for document, score in first] == [(d.id, s) for d, s in second]
    assert [score for _, score in first] == sorted((score for _, score in first), reverse=True)


def test_ties_are_broken_by_id_whatever_the_input_order():
    documents = [doc("c", "positroid cell"), doc("a", "positroid cell"), doc("b", "positroid cell")]
    assert [d.id for d, _ in BM25Index(documents).search("positroid")] == ["a", "b", "c"]
    assert [d.id for d, _ in BM25Index(documents[::-1]).search("positroid")] == ["a", "b", "c"]


def test_scores_follow_the_bm25_formula():
    documents = [
        doc("a", "necklace necklace cell"),
        doc("b", "cell cell cell cell"),
        doc("c", "plabic graph"),
    ]
    index = BM25Index(documents, k1=1.2, b=0.5)
    lengths = np.array([5, 6, 4])  # each id contributes one title-weighted term counted twice
    average = lengths.mean()
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * (1.2 + 1) / (2 + 1.2 * (1 - 0.5 + 0.5 * 5 / average))
    scores = index.scores("necklace")
    assert scores[0] == pytest.approx(expected)
    assert scores[1] == 0 and scores[2] == 0


def test_rarer_terms_weigh_more_and_repeated_query_terms_count_once():
    documents = [doc("x1", "cell rare"), doc("x2", "cell"), doc("x3", "cell"), doc("x4", "other")]
    index = BM25Index(documents)
    assert index.search("rare cell")[0][0].id == "x1"
    assert index.scores("cell cell cell").tolist() == index.scores("cell").tolist()


def test_title_words_count_twice():
    documents = [doc("p", "something else", title="necklace"), doc("q", "necklace something")]
    assert [d.id for d, _ in BM25Index(documents).search("necklace")] == ["p", "q"]


def test_a_query_without_matching_terms_returns_nothing():
    index = BM25Index(reference_documents())
    assert index.search("zzzzqqqq xylophone") == []
    assert index.search("") == []
    assert index.search("the of and") == []
    assert not index.scores("zzzzqqqq").any()


def test_top_k_limits_the_result_and_must_be_positive():
    index = BM25Index(reference_documents())
    assert len(index.search("Grassmannian", top_k=2)) == 2
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValidationError, match="top_k"):
            index.search("Grassmannian", top_k=bad)


def test_index_container_behaviour():
    index = BM25Index(reference_documents())
    assert len(index) == len(load_references())
    assert "Postnikov2006" in index and "Fake2020" not in index
    assert index.get("Postnikov2006").title.startswith("Total positivity")
    with pytest.raises(ValidationError, match="no document 'Fake2020'"):
        index.get("Fake2020")


def test_invalid_indexes_are_rejected():
    with pytest.raises(ValidationError, match="unique"):
        BM25Index([doc("a", "x"), doc("a", "y")])
    with pytest.raises(ValidationError, match="Document objects"):
        BM25Index(["plain text"])
    with pytest.raises(ValidationError, match="k1 >= 0"):
        BM25Index([doc("a", "x")], k1=-1)
    with pytest.raises(ValidationError, match="0 <= b <= 1"):
        BM25Index([doc("a", "x")], b=1.5)


def test_an_empty_index_finds_nothing():
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("anything") == []


def test_reference_documents_cover_the_database():
    documents = reference_documents()
    assert [d.id for d in documents] == [ref.key for ref in load_references()]
    postnikov = next(d for d in documents if d.id == "Postnikov2006")
    assert postnikov.kind == "reference"
    assert "A. Postnikov" in postnikov.text and "plabic graphs" in postnikov.text
    assert postnikov.meta["year"] == 2006


def test_statement_documents_cover_the_catalogue():
    documents = statement_documents()
    assert [d.id for d in documents] == [s.id for s in load_statements()]
    cell = next(d for d in documents if d.id == "def.positroid-cell")
    assert cell.kind == "statement" and cell.title == "Positroid cell"
    assert "Definition (status: theorem)." in cell.text
    assert "Postnikov2006" in cell.text
    conjectures = [d for d in documents if d.meta["status"] == "conjecture"]
    assert conjectures and all("status: conjecture" in d.text for d in conjectures)


def test_feature_documents_cover_the_catalogue():
    documents = feature_documents()
    assert [d.id for d in documents] == [f.id for f in load_catalog()]
    assert all(d.kind == "feature" for d in documents)
    assert next(d for d in documents if d.id == "AI19").title.startswith("Retrieval")


def test_api_documents_are_read_from_source_without_importing():
    documents = api_documents()
    by_id = {d.id: d for d in documents}
    assert len(by_id) == len(documents) > 500
    count = by_id["amplituhedron.positroids.enumeration.count_cells"]
    assert count.kind == "api" and count.title == "count_cells"
    assert count.meta == {"module": "amplituhedron.positroids.enumeration", "object": "function"}
    assert by_id["amplituhedron.positroids.affine.AffinePermutation"].meta["object"] == "class"
    assert by_id["amplituhedron.ai.retrieval"].meta["object"] == "module"
    assert "amplituhedron.ai.retrieval._singular" not in by_id
    assert all(d.text and "\n" not in d.text for d in documents)
    assert api_documents() == documents and api_documents() is not documents


def test_docs_documents_split_markdown_at_headings(tmp_path):
    (tmp_path / "guide").mkdir()
    (tmp_path / "_build").mkdir()
    (tmp_path / "index.md").write_text(
        "Welcome text.\n\n# Getting started\nInstall it.\n\n```python\n# not a heading\nx = 1\n```\n\n"
        "## Getting started\nSecond section with the same title.\n\n## Empty\n\n",
        encoding="utf-8",
    )
    (tmp_path / "guide" / "cells.rst").write_text(
        "Positroid cells\n===============\nText.\n", encoding="utf-8"
    )
    (tmp_path / "_build" / "skipped.md").write_text("# Built\nignored\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("# Not documentation\n", encoding="utf-8")
    documents = docs_documents(tmp_path)
    assert [d.id for d in documents] == [
        "guide/cells.rst",
        "index.md",
        "index.md#getting-started",
        "index.md#getting-started-2",
    ]
    assert documents[1].title == "index.md" and documents[1].text == "Welcome text."
    assert "# not a heading" in documents[2].text
    assert documents[2].title == "Getting started"
    assert all(d.kind == "docs" for d in documents)
    assert documents[0].meta == {"path": "guide/cells.rst"}
    assert BM25Index(documents).search("install")[0][0].id == "index.md#getting-started"


def test_docs_documents_needs_an_existing_folder(tmp_path):
    with pytest.raises(ValidationError, match="does not exist"):
        docs_documents(tmp_path / "missing")


def test_default_index_is_cached_and_spans_all_corpora():
    index = default_index()
    assert default_index() is index
    kinds = {document.kind for document in index.documents}
    assert kinds == {"reference", "statement", "feature", "api"}
    assert "Postnikov2006" in index and "def.positroid-cell" in index and "AI19" in index
    top = [document.id for document, _ in index.search("count positroid cells", top_k=5)]
    assert "amplituhedron.positroids.enumeration.count_cells" in top


def test_documents_compare_by_content_not_by_meta():
    assert Document("a", "t", "x", "test", {"n": 1}) == Document("a", "t", "x", "test", {"n": 2})
    assert len({Document("a", "t", "x", "test"), Document("a", "t", "x", "test", {"n": 2})}) == 1
