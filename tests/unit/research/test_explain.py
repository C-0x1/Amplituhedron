"""Explanations: topics, catalogue definitions, runnable examples and references."""

from __future__ import annotations

import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.explain import explain_topic, list_topics, run_example
from amplituhedron.research.references import get_reference
from amplituhedron.research.theorems import get_statement

REQUIRED_TOPICS = {
    "plucker coordinates",
    "positroid cell",
    "grassmann necklace",
    "le-diagram",
    "amplituhedron",
    "sign flips",
    "canonical form",
    "r-invariant",
    "momentum twistor",
    "cluster mutation",
}


def test_every_required_topic_is_listed():
    assert set(list_topics()) >= REQUIRED_TOPICS


@pytest.mark.parametrize("topic", list_topics())
def test_every_topic_has_a_runnable_example_and_existing_references(topic):
    output = run_example(topic)
    assert output
    explanation = explain_topic(topic)
    assert explanation.references
    for key in explanation.references:
        assert get_reference(key).key == key


@pytest.mark.parametrize(
    ("topic", "expected"),
    [
        ("plucker coordinates", "6 maximal minors"),
        ("positroid cell", "[6, 12, 10, 4, 1]"),
        ("le-diagram", "33 Le-diagrams"),
        ("amplituhedron", "True"),
        ("canonical form", "13/18000"),
        ("momentum twistor", "5 rows of length 4"),
    ],
)
def test_examples_print_the_expected_values(topic, expected):
    assert run_example(topic) == expected


def test_sign_flip_example_reports_the_sign_pattern():
    pattern = run_example("sign flips")
    assert set(pattern) <= {"+", "-"}
    assert pattern


def test_catalogue_definitions_come_from_the_theorem_catalogue():
    explanation = explain_topic("positroid cell")
    assert explanation.source == "def.positroid-cell"
    assert explanation.definition == get_statement("def.positroid-cell").statement
    assert explain_topic("sign flips").source == "thm.signflip-m2"


def test_topic_matching_ignores_case_hyphens_and_underscores():
    assert explain_topic("Le diagram").topic == "le-diagram"
    assert explain_topic("LE_DIAGRAM").topic == "le-diagram"
    assert explain_topic("  Canonical   Form ").topic == "canonical form"


def test_unknown_topic_lists_the_known_ones():
    with pytest.raises(ValidationError) as excinfo:
        explain_topic("tropical geometry")
    assert "positroid cell" in str(excinfo.value)


def test_markdown_representation_for_notebooks_contains_definition_code_and_references():
    text = explain_topic("cluster mutation")._repr_markdown_()
    assert text.startswith("### Cluster Mutation")
    assert "```python" in text
    assert "Quiver.from_arrows" in text
    assert "Fomin" in text


def test_formatted_references_are_plain_lines():
    lines = explain_topic("r-invariant").formatted_references()
    assert len(lines) == 2
    assert all(isinstance(line, str) and line for line in lines)
