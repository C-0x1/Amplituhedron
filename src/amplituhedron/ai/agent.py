"""A tool-calling loop: the model asks for laboratory computations and receives their exact results.

:func:`run_agent` sends the conversation to a client together with the tools on offer. When the model
answers with tool calls, each call is executed through :func:`~amplituhedron.ai.toolkit.call_tool`, the
results are appended to the conversation and the model is asked again. The loop ends when the model answers
without tool calls or when ``max_steps`` requests have been made.

A tool that fails does not interrupt the loop: the failure is returned to the model as the result of the
call, so that it can correct its arguments. Only tools that were offered can be run. Provider errors are not
caught here; wrap the client (retries, fallback) to handle them.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client, tool_call_reply
>>> client = mock_client([tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2, 4) has 33 cells."])
>>> run = run_agent(client, "How many positroid cells does Gr(2, 4) have?", tools=["count_cells"])
>>> run.final_text, run.steps, run.stopped_reason
('Gr(2, 4) has 33 cells.', 2, 'completed')
>>> run.tool_events[0]["result"]["result"]
33
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.messages import ChatResponse, Message, ToolSpec, Usage, tool_result
from amplituhedron.ai.toolkit import call_tool, tool_specs
from amplituhedron.core.errors import ValidationError

__all__ = ["STOP_REASONS", "AgentRun", "run_agent"]

__features__ = ("AI12",)

STOP_REASONS = ("completed", "length", "max_steps")
"""Why a run ended: a final answer, a final answer cut off by the output limit, or the step limit."""


@dataclass
class AgentRun:
    """The outcome of one agent loop.

    Parameters
    ----------
    final_text
        The text of the last model answer (empty if the step limit was reached during tool calls).
    messages
        The whole conversation, including assistant turns and tool results.
    tool_events
        One dictionary per executed call with the keys ``name``, ``arguments`` and ``result``; the result
        is the dictionary returned by :func:`~amplituhedron.ai.toolkit.call_tool`.
    steps
        The number of model requests that were made.
    usage
        Token counts summed over all requests.
    stopped_reason
        One of :data:`STOP_REASONS`.
    model, provider
        As reported by the last response.
    """

    final_text: str
    messages: list[Message]
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    stopped_reason: str = "completed"
    model: str = ""
    provider: str = ""

    @property
    def completed(self) -> bool:
        """Whether the model gave a final answer within the step limit."""
        return self.stopped_reason != "max_steps"


def run_agent(
    client: SupportsComplete,
    messages: Sequence[Message] | str,
    tools: Sequence[ToolSpec | str] | None = None,
    max_steps: int = 8,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> AgentRun:
    """Let the model answer a conversation with the help of laboratory tools.

    Parameters
    ----------
    client
        Anything with a ``complete`` method: a chat client or a wrapper around one.
    messages
        The conversation so far, or one prompt string.
    tools
        Tool names or specifications to offer. ``None`` offers every registered tool; an empty sequence
        offers none, which makes the loop a single plain request.
    max_steps
        The largest number of model requests.
    on_event
        Called after every model answer with ``{"type": "model", "step", "text", "tool_calls"}`` and
        after every tool call with ``{"type": "tool", "step", "name", "arguments", "result"}``.

    Returns
    -------
    AgentRun
        The final text, the full conversation, the tool events and the reason the loop stopped.

    Raises
    ------
    ValidationError
        If ``max_steps`` is not a positive integer, a tool name is unknown or the conversation is empty.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValidationError(f"max_steps must be a positive integer, got {max_steps!r}")
    specs = _offered(tools)
    offered = {spec.name for spec in specs}
    conversation = _as_conversation(messages)
    run = AgentRun(final_text="", messages=conversation)
    continuation: Mapping[str, Any] | None = None
    for step in range(1, max_steps + 1):
        response = client.complete(conversation, tools=specs or None, continuation=continuation)
        continuation = response.continuation
        conversation.append(response.as_message())
        run.steps = step
        run.usage = run.usage + response.usage
        run.final_text, run.model, run.provider = response.text, response.model, response.provider
        _emit(on_event, _model_event(step, response))
        if not response.tool_calls:
            run.stopped_reason = "length" if response.truncated else "completed"
            return run
        for call in response.tool_calls:
            result = _run_tool(call.name, call.arguments, offered)
            event = {"name": call.name, "arguments": dict(call.arguments), "result": result}
            run.tool_events.append(event)
            conversation.append(tool_result(call.id, json.dumps(result, ensure_ascii=False)))
            _emit(on_event, {"type": "tool", "step": step, **event})
    run.stopped_reason = "max_steps"
    return run


def _offered(tools: Sequence[ToolSpec | str] | None) -> list[ToolSpec]:
    """Resolve tool names to specifications; ``None`` means every registered tool."""
    if tools is None:
        return tool_specs()
    if isinstance(tools, str):
        raise ValidationError("tools must be a sequence of names or specifications, not one string")
    names = [item for item in tools if isinstance(item, str)]
    by_name = {spec.name: spec for spec in tool_specs(names)} if names else {}
    specs: list[ToolSpec] = []
    for item in tools:
        if isinstance(item, ToolSpec):
            specs.append(item)
        elif isinstance(item, str):
            specs.append(by_name[item])
        else:
            raise ValidationError(f"a tool must be a name or a ToolSpec, got {type(item).__name__}")
    if len({spec.name for spec in specs}) != len(specs):
        raise ValidationError("the same tool was offered twice")
    return specs


def _as_conversation(messages: Sequence[Message] | str) -> list[Message]:
    if isinstance(messages, str):
        return [Message("user", messages)]
    conversation = list(messages)
    if not conversation or not all(isinstance(message, Message) for message in conversation):
        raise ValidationError(
            "messages must be a non-empty sequence of Message objects, or one prompt string"
        )
    return conversation


def _run_tool(name: str, arguments: Mapping[str, Any], offered: set[str]) -> dict[str, Any]:
    """Run one call; a tool that was not offered is answered with a structured failure."""
    if name not in offered:
        message = f"the tool {name!r} was not offered; choose one of {sorted(offered)}"
        return {"ok": False, "error": "ValidationError", "message": message, "tool": name}
    return call_tool(name, arguments)


def _model_event(step: int, response: ChatResponse) -> dict[str, Any]:
    calls = [call.to_dict() for call in response.tool_calls]
    return {"type": "model", "step": step, "text": response.text, "tool_calls": calls}


def _emit(on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    if on_event is not None:
        on_event(event)
