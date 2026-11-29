"""Diagnosis: a deterministic remedy for each kind of error, which the model may only phrase.

The remedy depends only on the class of the exception, found along its method resolution order, so
the advice for an error is the same on every run. remedy_table lists the remedy of each class. An
optional-dependency error names the extra to install, which is read from its message. With a client,
the model phrases the remedy for the reader, but the remedy kept in data is the deterministic one.

Examples
--------
>>> from amplituhedron.core.errors import OptionalDependencyError
>>> message = "'jax' is required; install it with: pip install 'amplituhedron[accel]'"
>>> "pip install 'amplituhedron[accel]'" in diagnose_exception(OptionalDependencyError(message)).text
True
"""

from __future__ import annotations

import re
from dataclasses import replace

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError

__all__ = ["DIAGNOSE_PROMPT", "diagnose_exception", "remedy_table"]
__features__ = ("AI45",)

_REMEDIES: dict[str, str] = {
    "ValidationError": (
        "An argument has a value that the function refuses. The message names it: check its type, "
        "its range and its form against the documentation."
    ),
    "DimensionError": (
        "A matrix or vector has the wrong shape. A k x n matrix needs k rows and n columns, and the "
        "sizes must agree with the other arguments."
    ),
    "PositivityError": (
        "A positivity assumption is violated: some maximal minor has the wrong sign. Test the matrix "
        "with classify before calling a function that needs positivity."
    ),
    "DegeneracyError": (
        "The configuration is degenerate: it is rank deficient, singular or on a spurious pole. Use "
        "exact mode, or choose a configuration in general position."
    ),
    "PrecisionError": (
        "The requested accuracy could not be reached in floating point. Increase precision_digits in "
        "the configuration, or use exact arithmetic."
    ),
    "OptionalDependencyError": (
        "An optional dependency is missing. Install its group with: pip install 'amplituhedron[<extra>]'."
    ),
    "ProviderError": (
        "The model provider refused or failed the request. Check the API key, the model name and the "
        "base URL."
    ),
    "BudgetExceeded": (
        "The token or cost budget of the usage tracker is spent. Raise budget_tokens or budget_usd in "
        "the AI configuration, or start a new tracker."
    ),
}

DIAGNOSE_PROMPT = register_prompt(
    PromptTemplate(
        "diagnose-error",
        "1",
        "Rephrase the remedy below for the person who met the error, in two sentences. Keep the install "
        "command or the parameter names exactly as written, and add no other advice.\n\n"
        "Error: {{error}}\nRemedy: {{remedy}}",
    )
)
"""The prompt template that phrases a remedy."""

_FEATURE = "AI45"
_GENERIC = (
    "The message above names the problem. Read the traceback from the bottom, and check the arguments "
    "against the documentation."
)


def remedy_table() -> dict[str, str]:
    """The remedy of each exception class that has one, keyed by the class name."""
    return dict(_REMEDIES)


def diagnose_exception(exc: BaseException, client: SupportsComplete | None = None) -> AIResult:
    """Say what to do about an exception.

    Parameters
    ----------
    exc
        The exception to diagnose.
    client
        The chat client, used only to phrase the remedy. ``None`` returns the remedy itself.

    Returns
    -------
    AIResult
        The remedy as ``text``, labelled UNVERIFIED because it is general guidance and not a computed result.
        ``data`` holds the matched ``class`` and the deterministic ``remedy``.

    Raises
    ------
    ValidationError
        If the argument is not an exception.
    """
    if not isinstance(exc, BaseException):
        raise ValidationError("diagnose needs an exception")
    name, remedy = _remedy_for(exc)
    if client is None:
        return AIResult(
            text=remedy,
            label=Label.UNVERIFIED,
            feature=_FEATURE,
            data={"class": name, "remedy": remedy},
        )
    reply = run_copilot(
        _FEATURE,
        DIAGNOSE_PROMPT.name,
        {"error": f"{name}: {exc}", "remedy": remedy},
        client=client,
    )
    return replace(reply, data={"class": name, "remedy": remedy})


def _remedy_for(exc: BaseException) -> tuple[str, str]:
    for cls in type(exc).__mro__:
        if cls.__name__ not in _REMEDIES:
            continue
        remedy = _REMEDIES[cls.__name__]
        if cls.__name__ == "OptionalDependencyError":
            remedy = remedy.replace("<extra>", _extra(str(exc)))
        if cls.__name__ == "ProviderError" and getattr(exc, "retryable", False):
            remedy += " The failure is marked retryable, so repeating the request later may succeed."
        return cls.__name__, remedy
    return type(exc).__name__, _GENERIC


def _extra(message: str) -> str:
    found = re.search(r"amplituhedron\[([A-Za-z0-9_,\-]+)\]", message)
    return found.group(1) if found else "all"
