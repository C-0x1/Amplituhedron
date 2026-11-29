"""Prompt templates: rendering, hashes, the registry and the shared system prompt."""

from __future__ import annotations

import dataclasses

import pytest

from amplituhedron.ai.prompts import (
    LAB_ASSISTANT,
    PromptTemplate,
    get_prompt,
    list_prompts,
    register_prompt,
    unregister_prompt,
)
from amplituhedron.core.errors import ValidationError

TEMPLATE = PromptTemplate(
    "probe-cells", "1", "How many cells does Gr({{k}}, {{n}}) have? Recall k = {{ k }}."
)


@pytest.fixture
def registered():
    register_prompt(TEMPLATE)
    yield TEMPLATE
    unregister_prompt(TEMPLATE.name)


def test_render_fills_every_placeholder():
    assert TEMPLATE.render(k=2, n=4) == "How many cells does Gr(2, 4) have? Recall k = 2."
    assert TEMPLATE.variables == ("k", "n")


def test_rendering_with_a_missing_variable_raises():
    with pytest.raises(ValidationError, match="missing the variable"):
        TEMPLATE.render(k=2)
    with pytest.raises(ValidationError, match="k, n"):
        TEMPLATE.render()


def test_rendering_with_an_unexpected_variable_raises():
    with pytest.raises(ValidationError, match="no placeholder for the variable"):
        TEMPLATE.render(k=2, n=4, m=4)


def test_single_braces_and_dollar_signs_are_ordinary_text():
    template = PromptTemplate(
        "probe-latex", "1", r"Simplify $\binom{n}{k}$ for n = {{n}} and the set {1, 2}."
    )
    assert template.variables == ("n",)
    assert template.render(n=5) == r"Simplify $\binom{n}{k}$ for n = 5 and the set {1, 2}."


def test_values_containing_placeholder_syntax_are_not_expanded_again():
    template = PromptTemplate("probe-nested", "1", "{{a}} then {{b}}")
    assert template.render(a="{{b}}", b="x") == "{{b}} then x"


def test_template_hash_changes_with_the_text_the_version_and_the_name():
    same = PromptTemplate("probe-cells", "1", TEMPLATE.text)
    assert same.template_hash == TEMPLATE.template_hash
    assert len(TEMPLATE.template_hash) == 64
    changed_text = dataclasses.replace(TEMPLATE, text=TEMPLATE.text + " Be brief.")
    changed_version = dataclasses.replace(TEMPLATE, version="2")
    changed_name = dataclasses.replace(TEMPLATE, name="probe-cells-b")
    hashes = {
        TEMPLATE.template_hash,
        changed_text.template_hash,
        changed_version.template_hash,
        changed_name.template_hash,
    }
    assert len(hashes) == 4


def test_field_boundaries_enter_the_hash():
    first = PromptTemplate("ab", "1", "c")
    second = PromptTemplate("a", "b1", "c")
    assert first.template_hash != second.template_hash


@pytest.mark.parametrize(
    ("name", "version", "text"),
    [
        ("Bad Name", "1", "text"),
        ("", "1", "text"),
        ("-leading", "1", "text"),
        ("ok", "", "text"),
        ("ok", "1", "   "),
        ("ok", 1, "text"),
        (None, "1", "text"),
    ],
)
def test_malformed_templates_are_rejected(name, version, text):
    with pytest.raises(ValidationError):
        PromptTemplate(name, version, text)


def test_registry_round_trip(registered):
    assert get_prompt("probe-cells") is registered
    assert registered in list_prompts()
    names = [template.name for template in list_prompts()]
    assert names == sorted(names)


def test_registering_the_same_template_twice_is_allowed(registered):
    assert register_prompt(PromptTemplate("probe-cells", "1", TEMPLATE.text)) == registered


def test_a_different_template_under_the_same_name_needs_replace(registered):
    newer = dataclasses.replace(TEMPLATE, version="2")
    with pytest.raises(ValidationError, match="already registered"):
        register_prompt(newer)
    assert register_prompt(newer, replace=True) is newer
    assert get_prompt("probe-cells").version == "2"


def test_unknown_prompts_and_wrong_objects_raise():
    with pytest.raises(ValidationError, match="unknown prompt 'no-such-prompt'"):
        get_prompt("no-such-prompt")
    with pytest.raises(ValidationError, match="needs a PromptTemplate"):
        register_prompt("lab-assistant")
    unregister_prompt("no-such-prompt")


def test_the_lab_assistant_prompt_states_the_four_rules():
    prompt = get_prompt(LAB_ASSISTANT)
    assert prompt.name == "lab-assistant"
    assert prompt.variables == ()
    text = prompt.render()
    assert "Use tools for every number" in text
    assert "Never present an unverified claim as a result" in text
    assert "Cite reference keys" in text
    assert "Say when something is unknown" in text
    assert "[Postnikov2006]" in text
