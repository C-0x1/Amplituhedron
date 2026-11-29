"""The chat panel: a scripted reply fills the output, and failures are shown without a traceback."""

from __future__ import annotations

import ipywidgets as widgets
import pytest

from amplituhedron.ai.chat_panel import NOTICE_TEXT, ChatPanel
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.mock import mock_client, tool_call_reply
from amplituhedron.ai.usage import BudgetExceeded

QUESTION = "How many positroid cells does Gr(2, 4) have?"


def _scripted() -> ChatPanel:
    client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2, 4) has 33 cells."])
    return ChatPanel(client=client)


def test_the_panel_is_built_without_a_notebook():
    panel = ChatPanel()
    assert isinstance(panel.box, widgets.VBox)
    assert isinstance(panel.input, widgets.Text) and isinstance(panel.button, widgets.Button)
    assert isinstance(panel.output, widgets.Output) and isinstance(panel.counter, widgets.HTML)
    assert panel.output.outputs == ()
    assert panel.history == [] and panel.transcript == []


def test_the_notice_is_part_of_the_panel_and_says_that_replies_are_unverified_model_output():
    panel = ChatPanel()
    assert panel.notice in panel.box.children
    assert panel.box.children[0] is panel.notice
    assert NOTICE_TEXT in panel.notice.value
    assert "model output" in NOTICE_TEXT and "unverified unless" in NOTICE_TEXT


def test_send_with_a_scripted_mock_fills_the_output():
    panel = _scripted()
    result = panel.send(QUESTION)
    assert isinstance(result, AIResult)
    assert result.label is Label.VERIFIED
    (bundle,) = panel.output.outputs
    assert bundle["output_type"] == "display_data"
    markdown = bundle["data"]["text/markdown"]
    assert markdown == f"**Question:** {QUESTION}\n\n{result.to_markdown()}"
    assert bundle["data"]["text/plain"] == markdown
    assert "Gr(2, 4) has 33 cells." in markdown
    assert "> Status: VERIFIED by computation" in markdown
    assert "count_cells" in markdown


def test_the_notice_stays_after_a_reply_and_after_clear():
    panel = _scripted()
    before = panel.notice.value
    panel.send(QUESTION)
    assert panel.notice.value == before and panel.box.children[0] is panel.notice
    panel.clear()
    assert panel.notice.value == before and panel.box.children[0] is panel.notice


def test_the_token_counter_adds_up_the_usage_of_every_reply():
    panel = ChatPanel(client=mock_client(["First reply.", "Second reply."]))
    assert "Tokens: 0 in, 0 out, 0 in total over 0 replies" in panel.counter.value
    first = panel.send("one?")
    second = panel.send("two?")
    assert panel.usage == first.usage + second.usage
    assert panel.usage.total > 0 and panel.replies == 2
    expected = (
        f"Tokens: {panel.usage.input_tokens} in, {panel.usage.output_tokens} out,"
        f" {panel.usage.total} in total over 2 replies"
    )
    assert expected in panel.counter.value
    assert len(panel.output.outputs) == 2 and len(panel.history) == 2


def test_the_send_button_asks_the_question_in_the_text_field_and_empties_it():
    panel = ChatPanel(client=mock_client(["A reply."]))
    panel.input.value = "  What is a positroid cell?  "
    panel.button.click()
    assert panel.input.value == ""
    assert panel.transcript[0].startswith("**Question:** What is a positroid cell?\n\n")
    assert panel.button.disabled is False and panel.status.value == ""


def test_an_empty_question_is_refused_with_a_visible_message():
    client = mock_client(["unused"])
    panel = ChatPanel(client=client)
    assert panel.send("   ") is None and panel.send() is None
    assert "Type a question first." in panel.status.value
    assert panel.output.outputs == () and client.responder.calls == []


def test_a_provider_failure_is_shown_in_the_status_line_and_nothing_is_added():
    panel = ChatPanel(client=mock_client([]))
    assert panel.send(QUESTION) is None
    assert "No reply: ProviderError" in panel.status.value
    assert panel.output.outputs == () and panel.history == [] and panel.replies == 0
    assert panel.button.disabled is False


def test_a_spent_budget_is_shown_in_the_status_line_with_its_text_escaped(monkeypatch):
    def refuse(question, client=None, max_steps=8):
        raise BudgetExceeded("the budget of <100> tokens is spent")

    monkeypatch.setattr("amplituhedron.ai.chat_panel.ask_laboratory", refuse)
    panel = ChatPanel()
    assert panel.send(QUESTION) is None
    assert "BudgetExceeded: the budget of &lt;100&gt; tokens is spent" in panel.status.value


def test_an_unexpected_error_is_not_swallowed(monkeypatch):
    def broken(question, client=None, max_steps=8):
        raise RuntimeError("bug")

    monkeypatch.setattr("amplituhedron.ai.chat_panel.ask_laboratory", broken)
    panel = ChatPanel()
    with pytest.raises(RuntimeError, match="bug"):
        panel.send(QUESTION)
    assert panel.button.disabled is False


def test_the_step_limit_is_passed_to_the_agent(monkeypatch):
    seen = {}

    def record(question, client=None, max_steps=8):
        seen.update(question=question, client=client, max_steps=max_steps)
        return AIResult("ok", Label.UNVERIFIED)

    monkeypatch.setattr("amplituhedron.ai.chat_panel.ask_laboratory", record)
    client = mock_client([])
    ChatPanel(client=client, max_steps=3).send(" hello ")
    assert seen == {"question": "hello", "client": client, "max_steps": 3}


def test_clear_empties_the_transcript_and_keeps_the_token_totals():
    panel = _scripted()
    panel.send(QUESTION)
    spent = panel.usage
    panel.clear()
    assert panel.output.outputs == () and panel.history == [] and panel.transcript == []
    assert panel.usage == spent and panel.replies == 1
    assert f"{spent.total} in total over 1 replies" in panel.counter.value


def test_show_outside_ipython_does_nothing_and_the_panel_has_a_widget_view():
    panel = ChatPanel()
    assert panel.show() is None
    assert "application/vnd.jupyter.widget-view+json" in panel._repr_mimebundle_()


def test_show_inside_ipython_displays_the_box(monkeypatch):
    shown = []
    monkeypatch.setattr("IPython.get_ipython", lambda: object())
    monkeypatch.setattr("IPython.display.display", shown.append)
    panel = ChatPanel()
    panel.show()
    assert shown == [panel.box]
