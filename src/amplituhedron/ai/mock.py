"""A deterministic offline provider, and cassettes that record and replay real conversations.

The mock makes every notebook, test and documentation example run without a key or a network.
:class:`MockProvider` answers from a script, from pattern rules, or with a predictable echo.
Cassettes store the answers of a real provider once (:func:`record`) and serve them again offline
(:func:`replay`), keyed by a hash of the request that ignores volatile details such as call identifiers.

Examples
--------
>>> client = mock_client(rules=[(r"cells", "Gr+(2,4) has 33 positroid cells.")])
>>> client.chat("How many cells?")
'Gr+(2,4) has 33 positroid cells.'
>>> client.chat("Anything else")
'[mock] Anything else'
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from amplituhedron.ai.client import ChatClient, ClientWrapper, SupportsComplete
from amplituhedron.ai.config import AIConfig
from amplituhedron.ai.messages import ChatResponse, Message, ProviderError, ToolCall, ToolSpec, Usage
from amplituhedron.ai.models import MOCK_MODEL
from amplituhedron.ai.secrets import redact

__all__ = [
    "MockProvider",
    "RecordingClient",
    "mock_client",
    "record",
    "replay",
    "request_hash",
    "text_reply",
    "tool_call_reply",
]

__features__ = ("AI04",)

_ECHO_PREFIX = "[mock] "
_ECHO_LENGTH = 200

Reply = (
    ChatResponse
    | str
    | ProviderError
    | Callable[[Sequence[Message], Sequence[ToolSpec] | None], "ChatResponse | str | ProviderError"]
)


def _words(text: str) -> int:
    return len(text.split())


def text_reply(text: str) -> ChatResponse:
    """A mock answer made of text."""
    return ChatResponse(text, (), Usage(0, _words(text)), MOCK_MODEL, "mock", "stop")


def tool_call_reply(name: str, arguments: Mapping[str, Any], call_id: str = "call_1") -> ChatResponse:
    """A mock answer that calls one tool."""
    call = ToolCall(call_id, name, dict(arguments))
    return ChatResponse(
        "", (call,), Usage(0, _words(json.dumps(call.arguments))), MOCK_MODEL, "mock", "tool_calls"
    )


def _last_user_text(messages: Sequence[Message]) -> str:
    return next((message.content for message in reversed(messages) if message.role == "user"), "")


class MockProvider:
    """A scripted, rule-based or echoing stand-in for a model provider.

    Without a script and without a matching rule the answer is ``"[mock] "`` followed by the first 200
    characters of the last user message. Every request is recorded in :attr:`calls`.

    Parameters
    ----------
    script
        Replies consumed in order: a :class:`ChatResponse`, a string, a :class:`ProviderError` to raise,
        or a function of ``(messages, tools)`` returning one of these. When a script was given and is
        used up, the next request raises :class:`ProviderError`.
    rules
        Pairs ``(regular expression, reply)`` tried in order against the last user message when there is
        no script; the first match answers.
    """

    def __init__(
        self, script: Iterable[Reply] | None = None, rules: Iterable[tuple[str, Reply]] | None = None
    ) -> None:
        self._script: list[Reply] | None = list(script) if script is not None else None
        self._rules = [(re.compile(pattern), reply) for pattern, reply in (rules or ())]
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] | None = None) -> ChatResponse:
        """Answer the conversation deterministically."""
        self.calls.append({"messages": list(messages), "tools": list(tools or ())})
        prompt = _last_user_text(messages)
        if self._script is not None:
            if not self._script:
                raise ProviderError(None, "the mock script is exhausted", retryable=False, provider="mock")
            reply = self._script.pop(0)
        else:
            reply = next(
                (answer for pattern, answer in self._rules if pattern.search(prompt)),
                _ECHO_PREFIX + prompt[:_ECHO_LENGTH],
            )
        if callable(reply):
            reply = reply(messages, tools)
        if isinstance(reply, ProviderError):
            raise reply
        response = text_reply(reply) if isinstance(reply, str) else reply
        if not isinstance(response, ChatResponse):
            raise ProviderError(
                None, "a mock reply must be text or a ChatResponse", retryable=False, provider="mock"
            )
        usage = response.usage
        if usage.input_tokens == 0:
            usage = Usage(sum(_words(message.content) for message in messages), usage.output_tokens)
        return dataclasses.replace(
            response,
            usage=usage,
            model=response.model or MOCK_MODEL,
            provider="mock",
            stop_reason=response.stop_reason or ("tool_calls" if response.tool_calls else "stop"),
        )


def _mock_config() -> AIConfig:
    return AIConfig(provider="mock", model=MOCK_MODEL, base_url="", wire="mock")


def mock_client(
    script: Iterable[Reply] | None = None, rules: Iterable[tuple[str, Reply]] | None = None
) -> ChatClient:
    """A :class:`ChatClient` backed by a :class:`MockProvider`; the provider is its ``responder``."""
    return ChatClient(_mock_config(), responder=MockProvider(script, rules))


def request_hash(messages: Sequence[Message], tools: Sequence[ToolSpec] | None = None) -> str:
    """A stable SHA-256 digest of a request.

    It covers the roles, texts, tool names and tool arguments of the conversation and the tools on offer.
    Call identifiers, which providers generate afresh on every run, are replaced by their order of first
    appearance, so the same exchange hashes identically when it is replayed.

    Examples
    --------
    >>> from amplituhedron.ai.messages import user
    >>> request_hash([user("hello")]) == request_hash([user("hello")])
    True
    >>> request_hash([user("hello")]) == request_hash([user("goodbye")])
    False
    """
    order: dict[str, int] = {}

    def position(identifier: str | None) -> int:
        return order.setdefault(identifier or "", len(order))

    conversation = [
        {
            "role": message.role,
            "content": message.content,
            "tool_calls": [[position(call.id), call.name, call.arguments] for call in message.tool_calls],
            "answers": position(message.tool_call_id) if message.role == "tool" else None,
        }
        for message in messages
    ]
    offered = [
        [tool.name, tool.description, tool.parameters]
        for tool in sorted(tools or (), key=lambda tool: tool.name)
    ]
    canonical = json.dumps(
        {"messages": conversation, "tools": offered}, sort_keys=True, ensure_ascii=True, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RecordingClient(ClientWrapper):
    """A client that appends every answer of the wrapped client to a cassette file."""

    def __init__(self, client: SupportsComplete, path: str | Path) -> None:
        super().__init__(client)
        self.path = Path(path)

    def complete(
        self,
        messages: Sequence[Message] | str,
        tools: Sequence[ToolSpec] | None = None,
        continuation: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        """Ask the wrapped client and store the answer under the hash of the request."""
        conversation = [Message("user", messages)] if isinstance(messages, str) else list(messages)
        response = self.client.complete(conversation, tools, continuation, **overrides)
        stored = response.to_dict()
        stored["continuation"] = None
        line = json.dumps(
            {"request_hash": request_hash(conversation, tools), "response": stored}, sort_keys=True
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(redact(line) + "\n")
        return response


def record(client: SupportsComplete, path: str | Path) -> RecordingClient:
    """Wrap ``client`` so that each answer is appended to the cassette at ``path`` as one JSON line.

    A line holds the request hash and the answer without the raw provider payload. Keys are never part of
    a cassette, and each line is redacted before it is written.
    """
    return RecordingClient(client, path)


class _Cassette:
    """The responder behind :func:`replay`: answers by request hash, in recorded order."""

    def __init__(self, path: Path) -> None:
        self._answers: dict[str, list[ChatResponse]] = {}
        self._served: dict[str, int] = {}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ProviderError(
                None, f"cannot read the cassette {path.name}: {exc.strerror}", provider="mock"
            ) from None
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                digest, response = str(entry["request_hash"]), ChatResponse.from_dict(entry["response"])
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ProviderError(
                    None,
                    f"line {number} of the cassette {path.name} is not a recorded answer",
                    provider="mock",
                ) from None
            self._answers.setdefault(digest, []).append(response)

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec] | None = None) -> ChatResponse:
        digest = request_hash(messages, tools)
        answers = self._answers.get(digest)
        if not answers:
            raise ProviderError(
                None,
                f"the cassette holds no answer for this request (hash {digest[:12]}); record it first",
                retryable=False,
                provider="mock",
            )
        index = min(self._served.get(digest, 0), len(answers) - 1)
        self._served[digest] = index + 1
        return answers[index]


def replay(path: str | Path) -> ChatClient:
    """A client that answers from the cassette at ``path`` without any network access.

    A request recorded several times is answered in the recorded order, and its last answer repeats.

    Raises
    ------
    ProviderError
        If the cassette cannot be read, or (on use) a request was never recorded.
    """
    return ChatClient(_mock_config(), responder=_Cassette(Path(path)))
