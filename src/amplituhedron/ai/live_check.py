"""An end-to-end check of the assistant against the configured provider.

:func:`run_live_check` sends a few small requests to the provider selected by the environment and reports
what happened, one :class:`CheckResult` per step:

``provider``
    The provider and the model in use. It fails when no key is set, because then only the offline mock
    is available (pass ``allow_mock=True`` to accept the mock).
``models``
    The provider lists at least one model.
``completion``
    A plain request is answered.
``tool-call``
    The model answers a counting question by calling the laboratory tool ``count_cells``, and its
    final answer contains the exact result, 33.
``usage``
    The provider reported positive token counts.
``redaction``
    No key material appears in any of the reported details.

A step that fails is recorded with its error message, and the later steps still run. The check costs a
few hundred tokens. Run it with ``python -m amplituhedron.ai.live_check`` or ``amplituhedron verify --live``.

Without a key, ``python -m amplituhedron.ai.live_check --allow-mock`` rehearses the same steps offline
with a scripted mock. The tool call of the rehearsal is a real exact computation, but no model is
contacted, and the report says so in its first line.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client, tool_call_reply
>>> script = ["READY", tool_call_reply("count_cells", {"k": 2, "n": 4}), "Gr(2,4) has 33 cells."]
>>> results = run_live_check(mock_client(script), allow_mock=True)
>>> [result.name for result in results]
['provider', 'models', 'completion', 'tool-call', 'usage', 'redaction']
>>> all(result.passed for result in results)
True
>>> format_results(results).splitlines()[-1]
'LIVE CHECK PASSED'
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from amplituhedron.ai.agent import run_agent
from amplituhedron.ai.client import ChatClient
from amplituhedron.ai.models import list_models
from amplituhedron.ai.secrets import KEY_VARIABLES, redact
from amplituhedron.ai.usage import TrackedClient, UsageTracker

__all__ = ["STEPS", "CheckResult", "format_results", "run_live_check"]

STEPS = ("provider", "models", "completion", "tool-call", "usage", "redaction")
"""The names of the steps, in the order in which they run."""

COMPLETION_PROMPT = "Reply with the single word READY"
TOOL_PROMPT = (
    "How many positroid cells does the totally non-negative Grassmannian Gr(2,4) have? Use the tools."
)
_EXPECTED_CELLS = "33"
_MIN_SECRET_LENGTH = 8
_NO_CLIENT = "not run: no usable provider (see the provider step)"


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one step: its name, whether it passed, a safe description and its duration."""

    name: str
    passed: bool
    detail: str
    seconds: float


class _StepFailed(Exception):
    """Raised inside a step whose condition does not hold; the message becomes the detail."""


def _key_variables() -> str:
    names = [KEY_VARIABLES[provider] for provider in ("openai", "anthropic", "xai")]
    return f"{names[0]} (or {names[1]} or {names[2]})"


def _run(name: str, step: Callable[[], str]) -> CheckResult:
    """Run one step; any failure becomes a failed result whose detail carries no key material."""
    started = time.perf_counter()
    try:
        detail, passed = step(), True
    except _StepFailed as exc:
        detail, passed = str(exc), False
    except Exception as exc:  # a live check reports every failure of a step, whatever its type
        detail, passed = f"{type(exc).__name__}: {exc}", False
    return CheckResult(name, passed, redact(detail), round(time.perf_counter() - started, 3))


def _leaks(text: str) -> bool:
    """Whether ``text`` holds the value of a key variable or anything that the redactor would mask."""
    secrets = [
        value.strip()
        for name, value in os.environ.items()
        if name.upper().endswith("_API_KEY") and len(value.strip()) >= _MIN_SECRET_LENGTH
    ]
    return any(secret in text for secret in secrets) or redact(text) != text


def run_live_check(client: ChatClient | None = None, allow_mock: bool = False) -> list[CheckResult]:
    """Check the assistant end to end and return one result per step of :data:`STEPS`.

    Parameters
    ----------
    client
        The client to check; by default a new client is built from the environment.
    allow_mock
        Accept the offline mock provider. Without it the check fails when no key is configured, since
        a mock answer says nothing about a real provider.

    Returns
    -------
    list[CheckResult]
        Six results, in the order of :data:`STEPS`. The function does not raise when a step fails.
    """
    results: list[CheckResult] = []
    holder: dict[str, ChatClient] = {}
    tracker = UsageTracker()

    def provider() -> str:
        candidate = client if client is not None else ChatClient()
        if candidate.config.wire == "mock" and not allow_mock:
            raise _StepFailed(
                f"no API key found: set {_key_variables()}; only the offline mock provider is available"
            )
        model = candidate.resolved_model()
        holder["client"] = candidate
        return f"provider {candidate.provider}, model {model}"

    def models() -> str:
        identifiers = list_models(holder["client"])
        if not identifiers:
            raise _StepFailed("the provider listed no models")
        return f"{len(identifiers)} model(s) listed"

    def completion() -> str:
        text = TrackedClient(holder["client"], tracker).chat(COMPLETION_PROMPT)
        if "ready" not in text.lower():
            raise _StepFailed(f"the answer does not contain READY: {text[:80]!r}")
        return "the model answered READY"

    def tool_call() -> str:
        run = run_agent(TrackedClient(holder["client"], tracker), TOOL_PROMPT, max_steps=6)
        called = [event["name"] for event in run.tool_events]
        if "count_cells" not in called:
            raise _StepFailed(f"the model did not call count_cells (tools called: {called or 'none'})")
        if _EXPECTED_CELLS not in run.final_text:
            raise _StepFailed(f"the final answer does not contain 33: {run.final_text[:120]!r}")
        return f"count_cells was called and the answer contains 33 ({run.steps} model requests)"

    def reported_usage() -> str:
        if tracker.input_tokens <= 0 or tracker.output_tokens <= 0:
            raise _StepFailed(
                f"token counts are not positive: input {tracker.input_tokens}, output {tracker.output_tokens}"
            )
        return (
            f"input {tracker.input_tokens}, output {tracker.output_tokens} tokens "
            f"in {tracker.requests} requests"
        )

    def redaction() -> str:
        leaking = [result.name for result in results if _leaks(result.detail)]
        if leaking:
            raise _StepFailed(f"key material found in the details of: {', '.join(leaking)}")
        return "no key material in any detail"

    def needs_client(step: Callable[[], str]) -> Callable[[], str]:
        def guarded() -> str:
            if "client" not in holder:
                raise _StepFailed(_NO_CLIENT)
            return step()

        return guarded

    results.append(_run("provider", provider))
    results.append(_run("models", needs_client(models)))
    results.append(_run("completion", needs_client(completion)))
    results.append(_run("tool-call", needs_client(tool_call)))
    results.append(_run("usage", needs_client(reported_usage)))
    results.append(_run("redaction", redaction))
    return results


def format_results(results: Sequence[CheckResult]) -> str:
    """One line per step starting with ``PASS`` or ``FAIL``, and a last line with the overall verdict.

    Examples
    --------
    >>> print(format_results([CheckResult("provider", True, "provider mock, model mock-1", 0.0)]))
    PASS provider: provider mock, model mock-1 (0.00 s)
    LIVE CHECK PASSED
    """
    lines = [
        f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.detail} ({result.seconds:.2f} s)"
        for result in results
    ]
    passed = bool(results) and all(result.passed for result in results)
    lines.append("LIVE CHECK PASSED" if passed else "LIVE CHECK FAILED")
    return "\n".join(lines)


REHEARSAL_NOTE = "Offline rehearsal with the scripted mock provider: no model was contacted."


def _default_client() -> ChatClient | None:
    """The client that :func:`main` checks; ``None`` builds one from the environment."""
    return None


def _rehearsal_client() -> ChatClient | None:
    """A scripted mock for an offline rehearsal, or ``None`` when a real provider is configured."""
    from amplituhedron.ai.config import load_ai_config
    from amplituhedron.ai.mock import mock_client, tool_call_reply
    from amplituhedron.core.errors import ValidationError

    try:
        provider = load_ai_config().provider
    except ValidationError:
        return None
    if provider != "mock":
        return None
    call = tool_call_reply("count_cells", {"k": 2, "n": 4})
    return mock_client(["READY", call, "Gr(2,4) has 33 positroid cells."])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the live check, print its report and return ``0`` only when every step passed."""
    parser = argparse.ArgumentParser(
        prog="python -m amplituhedron.ai.live_check",
        description="End-to-end check of the assistant against the configured provider.",
    )
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="without an API key, rehearse the steps offline with a scripted mock (no model is contacted)",
    )
    args = parser.parse_args(argv)
    client = _default_client()
    if client is None and args.allow_mock:
        client = _rehearsal_client()
        if client is not None:
            print(REHEARSAL_NOTE)
    results = run_live_check(client, allow_mock=args.allow_mock)
    print(format_results(results))
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":  # pragma: no cover - exercised through the command line
    raise SystemExit(main())
