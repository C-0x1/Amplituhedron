"""Tests of the research and assistant figures and of the runs behind them."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from amplituhedron.positroids.enumeration import count_cells
from amplituhedron.research.conjectures import CONJECTURE_STATUSES
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _research_data as data
from amplituhedron.viz.gallery import g10_research_ai

IDS = [
    "registry_timeline",
    "sweep_heatmap",
    "conjecture_lifecycle",
    "ai_architecture",
    "guardrail_flow",
    "sdk_surfaces",
]


def _all_text(fig):
    return [text.get_text() for ax in fig.axes for text in ax.texts] + [t.get_text() for t in fig.texts]


def test_the_six_figures_are_registered_with_distinct_texts(checks):
    checks.registration(g10_research_ai, IDS)


@pytest.mark.parametrize("id", IDS)
def test_each_function_returns_a_designed_canvas(checks, id):
    checks.figure(g10_research_ai, id)


def test_rendered_files_are_large_enough(checks, tmp_path):
    checks.rendering(g10_research_ai, IDS, tmp_path)


def test_registry_runs_are_finished_records_in_the_order_they_started():
    rows = data.registry_runs()
    assert len(rows) == 11 and all(row["status"] == "done" and row["duration"] > 0 for row in rows)
    starts = [row["start"] for row in rows]
    assert starts[0] == 0.0 and starts == sorted(starts)
    assert [row["task"] for row in rows].count("cell_census") == 4 and len({row["id"] for row in rows}) == 11
    assert rows[0]["label"] == "Gr(2, 5)" and rows[-1]["label"] == "n = 7"


def test_the_census_sweep_agrees_with_direct_counts():
    sweep = data.census_sweep()
    assert sweep is data.census_sweep() and sweep["done"] == len(sweep["totals"]) == 15
    for (k, n), total in sweep["totals"].items():
        assert total == count_cells(k, n)


def test_conjectures_follow_the_three_expected_paths_and_the_notebook_refuses_two_moves():
    cases = data.conjecture_cases()
    assert cases["statuses"] == CONJECTURE_STATUSES
    assert [case["path"] for case in cases["rows"]] == [
        ["open", "supported", "proved-elsewhere"],
        ["open", "refuted"],
        ["open", "supported"],
    ]
    assert cases["rows"][1]["point"] == {"n": 5} and cases["rows"][0]["checked"] == 8
    assert cases["refused"] == {"prove a refuted conjecture": True, "status 'theorem'": True}


def test_assistant_layers_count_what_the_package_registers():
    layers = data.assistant_layers()
    assert set(layers["providers"]) == {"openai", "xai", "anthropic", "openai-compatible", "mock"}
    assert layers["providers"]["anthropic"] == ("anthropic",) and sum(layers["tools"].values()) == 23
    assert layers["labels"][0] == "verified-by-computation" and len(layers["labels"]) == 4
    assert layers["features"] == sum(layers["categories"].values()) >= 60
    bands = data.assistant_bands()
    assert [band for band, _ in bands] == ["Providers", "Client", "Tools", "Guardrails", "Features"]
    assert [len(tiles) for _, tiles in bands] == [5, 4, 4, 4, 7]


def test_only_the_answer_a_tool_computed_is_verified():
    examples = data.guardrail_examples()
    assert [example["label"] for example in examples] == [
        "verified-by-computation",
        "unverified",
        "unverified",
    ]
    assert examples[0]["warnings"] == [] and examples[0]["tools"] == ["count_cells"]
    assert examples[1]["warnings"] == ["numbers without supporting computation: 140"]
    assert examples[2]["tools"] == [] and "131" in examples[2]["warnings"][0]


def test_every_interface_that_is_asked_returns_the_same_count():
    rows = data.interface_answers()
    assert [row["name"] for row in rows] == [
        "Python SDK",
        "Command line",
        "REST",
        "MCP tool server",
        "JavaScript",
    ]
    answers = {row["name"]: row["answer"] for row in rows}
    assert answers["Python SDK"] == answers["Command line"] == answers["MCP tool server"] == count_cells(2, 5)
    assert answers["REST"] in (131, None) and answers["JavaScript"] is None
    sizes = {row["name"]: row["size"] for row in rows}
    assert sizes["REST"] == ("13 routes" if answers["REST"] else "0 routes")
    assert sizes["MCP tool server"] == "23 tools" and rows[-1]["otherwise"] == "calls the REST route"
    assert sizes["JavaScript"] == "12 methods" and sizes["Command line"].endswith("commands")


def test_diagram_helpers_draw_a_label_an_arrow_and_a_titled_card():
    fig, ax = plt.subplots()
    cv.label(ax, 0.1, 0.2, "name", size=9, weight="bold", ha="right")
    cv.arrow(ax, (0.0, 0.0), (1.0, 1.0), bend=0.2)
    cv.titled_card(ax, (0.0, 0.0, 2.0, 0.8), "Title", "body")
    texts = [(text.get_text(), text.get_fontweight(), text.get_ha()) for text in ax.texts]
    patches = len(ax.patches)
    plt.close(fig)
    assert texts[0] == ("name", "bold", "right") and [name for name, _, _ in texts[1:]] == ["Title", "body"]
    assert patches == 3, "an arrow, a card and its coloured bar"


def test_registry_timeline_has_one_row_and_one_bar_for_each_record():
    fig = g10_research_ai.registry_timeline()
    plot = next(ax for ax in fig.axes if len(ax.patches) == 11)
    names = [tick.get_text() for tick in plot.get_yticklabels()]
    plt.close(fig)
    assert names[-1] == "cell census · Gr(2, 5)" and names[0] == "form independence · n = 7"
    assert fig.texts[0].get_text().startswith("11 experiments of 3 kinds")


def test_sweep_heatmap_writes_every_count_into_its_tile():
    fig = g10_research_ai.sweep_heatmap()
    plot = next(ax for ax in fig.axes if ax.images)
    numbers = [int(text.get_text()) for text in plot.texts]
    shown = np.asarray(plot.images[0].get_array())
    plt.close(fig)
    assert numbers == [15, 31, 63, 127, 255, 33, 131, 473, 1611, 5281, 15, 131, 883, 5111, 26799]
    assert shown.shape == (3, 5) and "to 26799 cells at Gr(3, 8)" in fig.texts[0].get_text()


def test_conjecture_lifecycle_shows_four_states_and_three_paths():
    fig = g10_research_ai.conjecture_lifecycle()
    text = _all_text(fig)
    plt.close(fig)
    assert all(status in text for status in CONJECTURE_STATUSES)
    assert "open → supported → proved-elsewhere" in text and "open → refuted" in text
    assert "counterexample at n = 5" in text and any("observed: yes" in line for line in text)


def test_ai_architecture_title_counts_the_layers():
    fig = g10_research_ai.ai_architecture()
    text = _all_text(fig)
    plt.close(fig)
    assert fig.texts[0].get_text() == "5 providers, one client, 23 exact tools, 4 answer labels, 66 features"
    assert "wire: anthropic" in text and "Research\ncopilots" in text and "16 features" in text


def test_guardrail_flow_marks_one_verified_answer():
    fig = g10_research_ai.guardrail_flow()
    text = _all_text(fig)
    plt.close(fig)
    assert text.count("verified-by-computation") == 1 and text.count("unverified") == 2
    assert "unsupported: 140" in text and "1 of 3 answers is verified" in fig.texts[0].get_text()


def test_sdk_surfaces_lists_five_interfaces_and_the_common_answer():
    fig = g10_research_ai.sdk_surfaces()
    text = _all_text(fig)
    plt.close(fig)
    assert text.count("131") >= 3 and "calls the REST route" in text
    assert "amplituhedron cells count --k 2 --n 5" in text and "all answer 131" in fig.texts[0].get_text()
