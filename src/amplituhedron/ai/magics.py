"""Notebook magics: ``%amp_ask`` asks the laboratory, and ``%%amp_explain`` explains a cell's last value.

Load the magics in a notebook with ``%load_ext amplituhedron.ai.magics``, or call
:func:`register_magics`. ``%amp_ask question`` answers a question with the laboratory's tools.
``%%amp_explain`` runs the cell and then explains its last value: the value is described by
:func:`~amplituhedron.ai.context.describe_object` and passed to the explainer that matches its
type. If the cell raises, the exception is diagnosed instead.

This module does not import IPython. It needs only an object with ``register_magic_function``
and ``run_cell``, which is what IPython passes to :func:`load_ipython_extension`.

Examples
--------
>>> explain_value(None).text
'The cell has no last value to explain. End the cell with an expression.'
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any

from amplituhedron.ai.ask import ask_laboratory
from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.code_explainer import explain_function
from amplituhedron.ai.context import describe_object
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.diagnose import diagnose_exception
from amplituhedron.ai.explain_objects import explain_cell, explain_matrix, explain_plabic
from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.ai.narrate import narrate_provenance
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Result
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.plabic import PlabicGraph

__all__ = [
    "EXPLAIN_VALUE_PROMPT",
    "MAGIC_NAMES",
    "explain_value",
    "load_ipython_extension",
    "register_magics",
]
__features__ = ("AI46",)

MAGIC_NAMES: tuple[str, ...] = ("amp_ask", "amp_explain")
"""The names of the magics: ``%amp_ask`` is a line magic, and ``%%amp_explain`` is a cell magic."""

_FEATURE = "AI46"

EXPLAIN_VALUE_PROMPT = register_prompt(
    PromptTemplate(
        "explain-value",
        "1",
        "Explain the value described below to a researcher in a few sentences. Use only the numbers in "
        "the description.\n\nDescription:\n{{description}}",
    )
)
"""The prompt template for a value that has no explainer of its own."""


def explain_value(value: Any, client: SupportsComplete | None = None) -> AIResult:
    """Explain a value with the explainer that matches its type.

    A positroid cell goes to :func:`~amplituhedron.ai.explain_objects.explain_cell`, a plabic
    graph to :func:`~amplituhedron.ai.explain_objects.explain_plabic`, a matrix to
    :func:`~amplituhedron.ai.explain_objects.explain_matrix`, a result with provenance to
    :func:`~amplituhedron.ai.narrate.narrate_provenance`, an exception to
    :func:`~amplituhedron.ai.diagnose.diagnose_exception`, and a function or class to
    :func:`~amplituhedron.ai.code_explainer.explain_function`. Any other value is described by
    :func:`~amplituhedron.ai.context.describe_object`, and the model explains the description.

    Parameters
    ----------
    value
        The value to explain. ``None`` gives a fixed message and makes no model call.
    client
        The chat client; ``None`` uses the configured client.
    """
    if value is None:
        return AIResult(
            text="The cell has no last value to explain. End the cell with an expression.",
            label=Label.UNVERIFIED,
            feature=_FEATURE,
        )
    if isinstance(value, AffinePermutation):
        return explain_cell(value, client=client)
    if isinstance(value, PlabicGraph):
        return explain_plabic(value.affine(), client=client)
    if isinstance(value, Result):
        return narrate_provenance(value, client=client)
    if isinstance(value, BaseException):
        return diagnose_exception(value, client=client)
    if _is_matrix(value):
        return explain_matrix(value, client=client)
    if callable(value):
        return explain_function(value, client=client)
    description = describe_object(value)
    return run_copilot(
        _FEATURE,
        EXPLAIN_VALUE_PROMPT.name,
        {"description": description},
        client=client,
        evidence=[{"name": "describe_object", "arguments": {}, "result": description}],
    )


def load_ipython_extension(ipython: Any, client: SupportsComplete | None = None) -> None:
    """Register ``%amp_ask`` and ``%%amp_explain`` on an IPython shell.

    IPython calls this function for ``%load_ext amplituhedron.ai.magics``.

    Parameters
    ----------
    ipython
        The shell: an object with ``register_magic_function`` and ``run_cell``.
    client
        The chat client that the magics use; ``None`` uses the configured client.

    Raises
    ------
    ValidationError
        If the object cannot register magics.
    """
    register = getattr(ipython, "register_magic_function", None)
    if not callable(register):
        raise ValidationError("an IPython shell with register_magic_function is needed")

    def amp_ask(line: str) -> AIResult:
        """Answer a question with the laboratory's tools: ``%amp_ask how many cells has Gr(2, 4)?``."""
        question = line.strip()
        if not question:
            return AIResult(
                text="Write a question after the magic, for example: %amp_ask how many cells has Gr(2, 4)?",
                label=Label.UNVERIFIED,
                feature=_FEATURE,
            )
        return ask_laboratory(question, client=client)

    def amp_explain(line: str, cell: str) -> AIResult:
        """Run the cell, then explain its last value; if the cell raises, diagnose the exception."""
        outcome = ipython.run_cell(cell)
        for attribute in ("error_before_exec", "error_in_exec"):
            error = getattr(outcome, attribute, None)
            if isinstance(error, BaseException):
                return diagnose_exception(error)
        return explain_value(getattr(outcome, "result", None), client=client)

    register(amp_ask, magic_kind="line", magic_name=MAGIC_NAMES[0])
    register(amp_explain, magic_kind="cell", magic_name=MAGIC_NAMES[1])


def register_magics(client: SupportsComplete | None = None) -> bool:
    """Register the magics on the running IPython shell, if there is one.

    Returns
    -------
    bool
        ``True`` when the magics were registered, and ``False`` when IPython is not installed
        or no shell is running (for example in a plain Python script).
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    if shell is None:
        return False
    load_ipython_extension(shell, client=client)
    return True


def _is_matrix(value: Any) -> bool:
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2 and not callable(value):
        return True
    if not isinstance(value, Sequence) or isinstance(value, str) or not value:
        return False
    rows = list(value)
    if not all(isinstance(row, Sequence) and not isinstance(row, str) and len(row) > 0 for row in rows):
        return False
    if len({len(row) for row in rows}) != 1:
        return False
    return all(isinstance(entry, numbers.Number) for row in rows for entry in row)
