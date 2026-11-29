"""Explanations of matrices, cells and plabic graphs: computed facts in the prompt and graded replies."""

from __future__ import annotations

from amplituhedron.ai.explain_objects import explain_cell, explain_matrix, explain_plabic
from amplituhedron.ai.labels import Label
from amplituhedron.ai.mock import mock_client
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.necklace import necklace_from_affine
from amplituhedron.positroids.plabic import PlabicGraph

TOP_GR24 = [[1, 1, 1, 1], [0, 1, 2, 3]]
CELL = AffinePermutation((2, 5, 4, 7))


def _prompt(client) -> str:
    messages = client.responder.calls[-1]["messages"]
    return next(m.content for m in reversed(messages) if m.role == "user")


def test_explain_matrix_prompt_carries_the_computed_facts():
    client = mock_client(["The cell is the top cell of dimension 4."])
    result = explain_matrix(TOP_GR24, client=client)
    prompt = _prompt(client)
    assert "classification totally-positive" in prompt
    assert "dimension 4" in prompt
    assert "vanishing minors none" in prompt
    assert result.feature == "AI22"
    assert [record["name"] for record in result.evidence] == [
        "classify",
        "cell_of",
        "dimension",
        "vanishing_minors",
    ]


def test_explain_matrix_is_verified_when_the_reply_repeats_computed_numbers():
    client = mock_client(["The cell is the top cell of dimension 4."])
    assert explain_matrix(TOP_GR24, client=client).label is Label.VERIFIED


def test_explain_matrix_is_unverified_when_the_reply_introduces_a_new_number():
    client = mock_client(["The cell is the top cell of dimension 37."])
    assert explain_matrix(TOP_GR24, client=client).label is Label.UNVERIFIED


def test_explain_cell_prompt_lists_the_dimension_and_every_necklace_entry():
    client = mock_client(["The cell has dimension 2."])
    explain_cell(CELL, client=client)
    prompt = _prompt(client)
    assert "dimension 2" in prompt
    for subset in necklace_from_affine(CELL):
        assert "{" + ",".join(str(label) for label in subset) + "}" in prompt


def test_explain_cell_is_verified_when_the_reply_repeats_the_dimension():
    client = mock_client(["The cell has dimension 2."])
    assert explain_cell(CELL, client=client).label is Label.VERIFIED


def test_explain_cell_is_unverified_when_the_reply_introduces_a_new_number():
    client = mock_client(["The cell has dimension 37."])
    assert explain_cell(CELL, client=client).label is Label.UNVERIFIED


def test_explain_cell_accepts_a_window_and_an_affine_permutation_alike():
    client = mock_client(["The cell has dimension 2."])
    from_window = explain_cell((2, 5, 4, 7), client=client)
    from_object = explain_cell(CELL, client=mock_client(["The cell has dimension 2."]))
    assert from_window.evidence == from_object.evidence


def test_explain_plabic_prompt_carries_the_graph_counts():
    graph = PlabicGraph.from_affine(CELL)
    counts = graph.counts()
    client = mock_client([f"The reduced graph has {counts['faces']} faces."])
    result = explain_plabic(CELL, client=client)
    prompt = _prompt(client)
    assert f"faces {counts['faces']}" in prompt
    assert f"reduced {'yes' if graph.is_reduced() else 'no'}" in prompt
    assert result.label is Label.VERIFIED
