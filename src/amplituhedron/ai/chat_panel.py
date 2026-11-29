"""A chat panel for notebooks: ask the laboratory a question and read the graded answer below it.

:class:`ChatPanel` is a small ipywidgets form with a text field, a Send button, an output area and
a token counter. Each question is answered by :func:`amplituhedron.ai.ask.ask_laboratory`, which
lets the model call the laboratory tools, and the answer is shown as the Markdown of its
:class:`~amplituhedron.ai.labels.AIResult`: the status line first, then the text, the evidence and
the sources.

A notice at the top of the panel is always visible. It says that replies are model output and that
a reply is unverified unless its status line says otherwise.

The panel also works without a notebook: :meth:`ChatPanel.send` can be called directly, and the
transcript is then available as :attr:`ChatPanel.transcript`.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> panel = ChatPanel(client=mock_client(["The laboratory counts positroid cells exactly."]))
>>> panel.send("What can you count?").label.value
'unverified'
>>> len(panel.output.outputs), "model output" in panel.notice.value
(1, True)
"""

from __future__ import annotations

import html
from typing import Any

import ipywidgets as widgets

from amplituhedron.ai.ask import ask_laboratory
from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.messages import ProviderError, Usage
from amplituhedron.core.errors import AmplituhedronError
from amplituhedron.viz.palette import FOAM, INK, VERMILION

__all__ = ["NOTICE_TEXT", "ChatPanel"]
__features__ = ("AI63",)

NOTICE_TEXT = (
    "Replies in this panel are model output. A reply is unverified unless its status line says that it"
    " was verified by computation or backed by the cited catalogue entries. Evidence is not proof."
)
"""The permanent notice shown at the top of every panel."""

_NOTICE_STYLE = f"background:{FOAM};color:{INK};border-left:4px solid {INK};padding:6px 10px"
_ERROR_STYLE = f"color:{VERMILION}"


def _bundle(markdown: str) -> dict[str, Any]:
    return {
        "output_type": "display_data",
        "data": {"text/markdown": markdown, "text/plain": markdown},
        "metadata": {},
    }


class ChatPanel:
    """A question field, a Send button, the transcript and a token counter.

    Parameters
    ----------
    client
        The chat client; ``None`` uses the configured client, which is an offline mock without a key.
    max_steps
        The largest number of model requests per question.

    Attributes
    ----------
    notice
        The permanent notice (an HTML widget).
    input, button
        The question field and the Send button.
    output
        The output area; it shows the transcript, one question and its reply after another.
    counter
        The token counter (an HTML widget).
    status
        A line for messages such as a provider error.
    box
        The container that holds all of the above.
    history
        The results of the questions answered so far.
    usage, replies
        The tokens used so far and the number of replies they paid for.
    transcript
        The Markdown shown in the output area, one entry per exchange.
    """

    def __init__(self, client: SupportsComplete | None = None, max_steps: int = 8) -> None:
        self.client = client
        self.max_steps = max_steps
        self.history: list[AIResult] = []
        self.transcript: list[str] = []
        self.usage = Usage()
        self.replies = 0
        self.notice = widgets.HTML(
            f'<div style="{_NOTICE_STYLE}"><b>Read this first.</b> {NOTICE_TEXT}</div>'
        )
        self.input = widgets.Text(
            placeholder="Ask the laboratory, for example: how many positroid cells does Gr(2, 5) have?",
            layout=widgets.Layout(width="auto", flex="1 1 auto"),
        )
        self.button = widgets.Button(description="Send", button_style="primary", icon="paper-plane")
        self.status = widgets.HTML()
        self.output = widgets.Output()
        self.counter = widgets.HTML()
        self.box = widgets.VBox(
            [self.notice, widgets.HBox([self.input, self.button]), self.status, self.output, self.counter]
        )
        self.button.on_click(self._on_click)
        self._show_counter()

    def _on_click(self, _button: Any) -> None:
        self.send()

    def _show_counter(self) -> None:
        self.counter.value = (
            f"<small>Tokens: {self.usage.input_tokens} in, {self.usage.output_tokens} out,"
            f" {self.usage.total} in total over {self.replies} replies</small>"
        )

    def _show_transcript(self) -> None:
        self.output.outputs = tuple(_bundle(entry) for entry in self.transcript)

    def _fail(self, message: str) -> None:
        self.status.value = f'<span style="{_ERROR_STYLE}">{html.escape(message)}</span>'

    def send(self, text: str | None = None) -> AIResult | None:
        """Ask one question and append the question and its graded reply to the output area.

        Parameters
        ----------
        text
            The question; ``None`` takes the content of the question field.

        Returns
        -------
        AIResult or None
            The graded reply, or ``None`` when the question was empty or the request failed. In
            both of those cases the status line of the panel says why, and nothing is added to the
            transcript.
        """
        question = (self.input.value if text is None else text).strip()
        if not question:
            self._fail("Type a question first.")
            return None
        self.button.disabled = True
        self.status.value = "<small>Waiting for the reply ...</small>"
        try:
            result = ask_laboratory(question, client=self.client, max_steps=self.max_steps)
        except (ProviderError, AmplituhedronError) as exc:
            self._fail(f"No reply: {type(exc).__name__}: {exc}")
            return None
        finally:
            self.button.disabled = False
        self.history.append(result)
        self.usage = self.usage + result.usage
        self.replies += 1
        self.transcript.append(f"**Question:** {question}\n\n{result.to_markdown()}")
        self._show_transcript()
        self._show_counter()
        self.status.value = ""
        self.input.value = ""
        return result

    def clear(self) -> None:
        """Empty the transcript and the history; the token counter keeps its totals."""
        self.history.clear()
        self.transcript.clear()
        self._show_transcript()
        self._show_counter()
        self.status.value = ""

    def show(self) -> None:
        """Display the panel inside IPython; outside IPython this does nothing."""
        try:
            from IPython import get_ipython
            from IPython.display import display
        except ImportError:  # pragma: no cover - IPython comes with ipywidgets
            return
        if get_ipython() is not None:
            display(self.box)

    def _repr_mimebundle_(self, **kwargs: Any) -> Any:
        """Rich display: a notebook shows the panel when it is the value of a cell."""
        return self.box._repr_mimebundle_(**kwargs)
