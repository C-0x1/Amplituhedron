"""Test suggestions: pytest source for the properties of a function, returned as text.

:func:`suggest_tests` writes a pytest module that asks for the properties worth testing: the
shape of the value, invariances of the input, and round trips. Without a client the module is a
fixed skeleton with empty argument sets, which pytest skips until they are filled in. With a
client, the model may write the tests, and its module is accepted only when
:func:`check_suggested_tests` finds no problem. The source is returned as text. It is never
executed here, so every suggested test needs a review before it is run.

Examples
--------
>>> from amplituhedron.positroids.enumeration import count_cells
>>> source = suggest_tests(count_cells)
>>> "from amplituhedron.positroids.enumeration import count_cells" in source
True
>>> check_suggested_tests(source)
[]
"""

from __future__ import annotations

import ast
import inspect
import re
import warnings
from collections.abc import Callable
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.ai.sandbox import check_source
from amplituhedron.core.errors import ValidationError

__all__ = ["SUGGEST_TESTS_PROMPT", "TEST_MODULES", "check_suggested_tests", "suggest_tests"]
__features__ = ("AI48",)

TEST_MODULES: tuple[str, ...] = ("pytest", "fractions", "amplituhedron")
"""The top-level modules that suggested tests may import."""

_FEATURE = "AI48"
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_REVIEW_NOTE = "Review every test before running it: nothing in this file has been executed."

SUGGEST_TESTS_PROMPT = register_prompt(
    PromptTemplate(
        "suggest-tests",
        "1",
        "Write pytest tests for the properties of the function below: the shape of its value, invariances "
        "of its input and round trips. Import only pytest, fractions and amplituhedron. Do not state an "
        "expected value that you have not been given. Reply with one Python code block.\n\n"
        "Function: {{function}}{{signature}}\n\nDocumentation:\n{{documentation}}\n\n"
        "Skeleton to start from:\n{{skeleton}}",
    )
)
"""The prompt template that asks the model for property tests."""

_SKELETON = '''"""Property tests suggested for {target}.

{note}
The argument sets below are empty placeholders, so pytest skips the parametrized tests until
you fill them in.
"""

import pytest

from {module} import {name}

# Each entry is one tuple of arguments for {name}{signature}.
ARGUMENTS = []


@pytest.mark.parametrize("arguments", ARGUMENTS)
def test_{label}_is_deterministic(arguments):
    """Two calls with the same arguments give the same value."""
    assert {name}(*arguments) == {name}(*arguments)


@pytest.mark.parametrize("arguments", ARGUMENTS)
def test_{label}_shape(arguments):
    """State the type, the length or the shape that every value must have."""
    value = {name}(*arguments)
    assert value is not None


def test_{label}_invariance():
    """State a symmetry of the input under which the value is unchanged, and assert it."""
    pytest.skip("write the invariance that {name} should satisfy")


def test_{label}_round_trip():
    """State the inverse operation, and assert that the round trip is the identity."""
    pytest.skip("write the round trip that {name} should satisfy")
'''


def suggest_tests(function: Callable[..., Any], client: SupportsComplete | None = None) -> str:
    """Pytest source that tests properties of a public function of the package.

    Parameters
    ----------
    function
        A top-level function or class of the ``amplituhedron`` package.
    client
        The chat client. ``None`` returns the fixed skeleton and makes no model call.

    Returns
    -------
    str
        The source of a pytest module. It parses, and it imports only the modules of
        :data:`TEST_MODULES`. It is not executed.

    Raises
    ------
    ValidationError
        If the argument is not a top-level callable of the ``amplituhedron`` package.

    Warns
    -----
    UserWarning
        If the model's tests fail :func:`check_suggested_tests`; the skeleton is returned instead.
    """
    module, name = _target(function)
    signature = _signature(function)
    skeleton = _SKELETON.format(
        target=f"{module}.{name}",
        note=_REVIEW_NOTE,
        module=module,
        name=name,
        signature=signature,
        label=re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "target",
    )
    if client is None:
        return skeleton
    reply = run_copilot(
        _FEATURE,
        SUGGEST_TESTS_PROMPT.name,
        {
            "function": f"{module}.{name}",
            "signature": signature,
            "documentation": inspect.getdoc(function) or "(no documentation)",
            "skeleton": skeleton,
        },
        client=client,
    )
    fenced = _FENCE.search(reply.text)
    candidate = (fenced.group(1) if fenced else reply.text).strip() + "\n"
    problems = check_suggested_tests(candidate)
    if problems:
        warnings.warn(
            "the model's tests were rejected and the skeleton is used: " + "; ".join(problems),
            UserWarning,
            stacklevel=2,
        )
        return skeleton
    return f"# Tests suggested by a model for {module}.{name}.\n# {_REVIEW_NOTE}\n\n{candidate}"


def check_suggested_tests(source: str) -> list[str]:
    """List what stops source code from being an acceptable suggestion; an empty list means nothing.

    The source is parsed and never executed. It must pass
    :func:`~amplituhedron.ai.sandbox.check_source` with the imports of :data:`TEST_MODULES`, and
    it must define at least one top-level function whose name starts with ``test_``.

    Examples
    --------
    >>> check_suggested_tests("import numpy")
    ["line 1: import of 'numpy' is not allowed", 'the module defines no test function']
    """
    problems = check_source(source, allowed_modules=TEST_MODULES)
    if any("syntax error" in problem for problem in problems):
        return problems
    tree = ast.parse(source)
    if not any(isinstance(node, ast.FunctionDef) and node.name.startswith("test_") for node in tree.body):
        problems.append("the module defines no test function")
    return problems


def _target(function: Any) -> tuple[str, str]:
    if not callable(function):
        raise ValidationError("suggest_tests needs a function or a class")
    module = getattr(function, "__module__", None) or ""
    name = getattr(function, "__qualname__", None) or ""
    if module.split(".")[0] != "amplituhedron":
        raise ValidationError("suggest_tests works for functions of the amplituhedron package only")
    if not name.isidentifier():
        raise ValidationError(f"{name!r} is not a top-level name, so a test module cannot import it")
    return module, name


def _signature(function: Any) -> str:
    for evaluate in (True, False):
        try:
            return str(inspect.signature(function, eval_str=evaluate))
        except Exception:  # an annotation that cannot be evaluated, or no signature at all
            continue
    return "(...)"
