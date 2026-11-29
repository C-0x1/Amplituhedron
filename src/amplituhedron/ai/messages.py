"""Provider-neutral message types for the assistant: messages, tool calls, usage and responses.

Every provider wire format (:mod:`~amplituhedron.ai.wire_openai_chat`,
:mod:`~amplituhedron.ai.wire_openai_responses`, :mod:`~amplituhedron.ai.wire_anthropic`) converts between its
own JSON and these frozen dataclasses, so the rest of the laboratory never sees provider-specific data.

Examples
--------
>>> conversation = [system("Answer briefly."), user("How many cells does Gr+(2,4) have?")]
>>> [m.role for m in conversation]
['system', 'user']
>>> (Usage(10, 5) + Usage(1, 2)).total
18
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from amplituhedron.core.errors import AmplituhedronError, ValidationError

__all__ = [
    "ROLES",
    "ChatResponse",
    "Message",
    "ProviderError",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "assistant",
    "system",
    "tool_result",
    "user",
]

ROLES = ("system", "user", "assistant", "tool")

_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_RETRYABLE = frozenset({408, 409, 429})
_TRUNCATED = frozenset({"length", "max_tokens"})


class ProviderError(AmplituhedronError):
    """A model provider refused, failed or returned something that cannot be used.

    Parameters
    ----------
    status
        The HTTP status code, or ``None`` when the failure is not an HTTP response.
    message
        A description that never contains key material.
    retryable
        Whether repeating the request may succeed. When omitted it is derived from ``status``:
        408, 409, 429 and every status of 500 or above are retryable.
    provider
        The provider name, when known.
    retry_after
        Seconds the provider asked the caller to wait, when it said so.

    Examples
    --------
    >>> ProviderError(429, "rate limited").retryable
    True
    >>> ProviderError(401, "bad key", provider="openai").retryable
    False
    """

    def __init__(
        self,
        status: int | None,
        message: str = "",
        retryable: bool | None = None,
        provider: str = "",
        retry_after: float | None = None,
    ) -> None:
        self.status = status
        self.message = message
        self.retryable = (
            (status is not None and (status in _RETRYABLE or status >= 500))
            if retryable is None
            else retryable
        )
        self.provider = provider
        self.retry_after = retry_after
        where = provider or "provider"
        code = f" (HTTP {status})" if status is not None else ""
        super().__init__(f"{where}{code}: {message}")


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call: a name, a description and a JSON Schema object for its arguments."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _TOOL_NAME.fullmatch(self.name):
            raise ValidationError(
                f"a tool name must be 1 to 64 letters, digits, '_' or '-', got {self.name!r}"
            )
        if not isinstance(self.parameters, Mapping):
            raise ValidationError("tool parameters must be a JSON Schema object (a dictionary)")
        schema = dict(self.parameters) or {"type": "object", "properties": {}}
        if schema.get("type", "object") != "object":
            raise ValidationError('the top level of a tool schema must have "type": "object"')
        object.__setattr__(self, "parameters", schema)


@dataclass(frozen=True)
class ToolCall:
    """A request by the model to run one tool with the given arguments."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict, hash=False)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-compatible dictionary; :meth:`from_dict` reverses it."""
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        """Rebuild a call from :meth:`to_dict` output."""
        return cls(str(data["id"]), str(data["name"]), dict(data.get("arguments") or {}))


@dataclass(frozen=True)
class Message:
    """One turn of a conversation.

    ``tool_calls`` is only allowed on assistant messages, and a tool message must name the call it answers.
    """

    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValidationError(f"role must be one of {ROLES}, got {self.role!r}")
        if not isinstance(self.content, str):
            raise ValidationError("message content must be a string")
        calls = tuple(self.tool_calls)
        if not all(isinstance(call, ToolCall) for call in calls):
            raise ValidationError("tool_calls must contain ToolCall objects")
        if calls and self.role != "assistant":
            raise ValidationError("only assistant messages may carry tool calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ValidationError("a tool message needs the id of the call it answers")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValidationError("only tool messages may carry a tool_call_id")
        object.__setattr__(self, "tool_calls", calls)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-compatible dictionary; :meth:`from_dict` reverses it."""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        """Rebuild a message from :meth:`to_dict` output."""
        calls = tuple(ToolCall.from_dict(call) for call in data.get("tool_calls") or ())
        return cls(str(data["role"]), str(data["content"]), calls, data.get("tool_call_id"))


@dataclass(frozen=True)
class Usage:
    """Token counts of one or more requests; instances add component-wise."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def __add__(self, other: object) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens)

    def __radd__(self, other: object) -> Usage:
        """Support ``sum(usages)``, whose first operand is the integer zero."""
        if isinstance(other, int) and other == 0:
            return self
        return NotImplemented


@dataclass(frozen=True)
class ChatResponse:
    """A provider's answer in neutral form.

    ``continuation`` carries whatever the provider needs to continue the same exchange cheaply (for example a
    previous response id); ``raw`` is the provider's JSON, kept for debugging and never needed by callers.
    """

    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = Usage()
    model: str = ""
    provider: str = ""
    stop_reason: str | None = None
    continuation: dict[str, Any] | None = field(default=None, hash=False)
    raw: dict[str, Any] = field(default_factory=dict, hash=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))

    @property
    def truncated(self) -> bool:
        """Whether the provider stopped because the output token limit was reached."""
        return self.stop_reason in _TRUNCATED

    def as_message(self) -> Message:
        """The assistant message to append to the conversation before answering its tool calls."""
        return Message("assistant", self.text, self.tool_calls)

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        """A JSON-compatible dictionary; the raw provider payload is left out unless requested."""
        data: dict[str, Any] = {
            "text": self.text,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "usage": {"input_tokens": self.usage.input_tokens, "output_tokens": self.usage.output_tokens},
            "model": self.model,
            "provider": self.provider,
            "stop_reason": self.stop_reason,
            "continuation": dict(self.continuation) if self.continuation is not None else None,
        }
        if include_raw:
            data["raw"] = dict(self.raw)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatResponse:
        """Rebuild a response from :meth:`to_dict` output."""
        usage = data.get("usage") or {}
        continuation = data.get("continuation")
        return cls(
            text=str(data.get("text", "")),
            tool_calls=tuple(ToolCall.from_dict(call) for call in data.get("tool_calls") or ()),
            usage=Usage(int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))),
            model=str(data.get("model", "")),
            provider=str(data.get("provider", "")),
            stop_reason=data.get("stop_reason"),
            continuation=dict(continuation) if continuation is not None else None,
            raw=dict(data.get("raw") or {}),
        )


def system(text: str) -> Message:
    """A system message: instructions that frame the whole conversation."""
    return Message("system", text)


def user(text: str) -> Message:
    """A user message."""
    return Message("user", text)


def assistant(text: str, tool_calls: Iterable[ToolCall] = ()) -> Message:
    """An assistant message, optionally carrying the tool calls it made."""
    return Message("assistant", text, tuple(tool_calls))


def tool_result(call_id: str, content: str) -> Message:
    """The result of the tool call ``call_id``, as text (usually JSON)."""
    return Message("tool", content, (), call_id)
