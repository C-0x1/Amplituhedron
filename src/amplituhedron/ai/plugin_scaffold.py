"""Plugin scaffolding: a skeleton of a plugin, from a fixed template or adapted by a model.

:func:`scaffold_plugin` returns the files of a small plugin project: one module, a
``pyproject.toml`` that advertises it under the plugin entry point group, and a ``README.md``.
Without a client the module is a fixed template whose only variable parts are the names
derived from the description. With a client, the model may adapt the template, and its module
is accepted only when :func:`check_plugin_source` finds no problem. Otherwise the template is
returned and a :class:`UserWarning` says why. Model-written source is checked statically and
is never imported or run here.

Examples
--------
>>> files = scaffold_plugin("Count cells by rank")
>>> sorted(files)
['README.md', 'amp_count_cells_by_plugin.py', 'pyproject.toml']
>>> check_plugin_source(files["amp_count_cells_by_plugin.py"])
[]
"""

from __future__ import annotations

import ast
import re
import warnings

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.ai.sandbox import ALLOWED_MODULES, check_source
from amplituhedron.core.errors import ValidationError

__all__ = ["PLUGIN_MODULES", "SCAFFOLD_PROMPT", "check_plugin_source", "scaffold_plugin"]
__features__ = ("AI47",)

PLUGIN_MODULES: tuple[str, ...] = (*ALLOWED_MODULES, "typing", "__future__")
"""The top-level modules that a scaffolded plugin may import."""

_FEATURE = "AI47"
_PLUGIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

SCAFFOLD_PROMPT = register_prompt(
    PromptTemplate(
        "scaffold-plugin",
        "1",
        "Adapt the plugin module below to the description. Keep the constants NAME and VERSION and the "
        "function register(api). Import only from amplituhedron, math, fractions, itertools, typing and "
        "__future__. Reply with the complete module in one Python code block.\n\n"
        "Description: {{description}}\n\nModule:\n{{module}}",
    )
)
"""The prompt template that asks the model to adapt the template module."""

_MODULE = '''"""{summary}

A plugin skeleton for the Amplituhedron laboratory. Replace the body of ``_task`` with your own
computation, and add further registrations to ``register``.
"""

from __future__ import annotations

from typing import Any

from amplituhedron.positroids.enumeration import count_cells

NAME = "{name}"
VERSION = "0.1.0"

__all__ = ["NAME", "VERSION", "register"]


def _task(config: Any, rng: Any, step: Any) -> dict[str, Any]:
    """Count the positroid cells of Gr>=0(k, n). Replace this with your own computation."""
    k = int(config.parameters.get("k", 2))
    n = int(config.parameters.get("n", 4))
    return {{"k": k, "n": n, "cells": count_cells(k, n)}}


def register(api: Any) -> None:
    """Add the experiment task of this plugin to the laboratory."""
    api.add_task("{name}-task", _task)
'''

_PYPROJECT = """[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "{name}-plugin"
version = "0.1.0"
description = "{summary}"
readme = "README.md"
requires-python = ">=3.11"
dependencies = ["amplituhedron>=0.1.0"]

[project.entry-points."amplituhedron.plugins"]
{name} = "{module}"

[tool.hatch.build.targets.wheel]
only-include = ["{module}.py"]
"""

_README = """# {name}

{summary}

This folder is a plugin skeleton for the Amplituhedron laboratory.

## Try it without installing

```python
from amplituhedron.plugins.registry import load_plugin

print(load_plugin("{module}.py"))
```

## Install it

```bash
pip install -e .
```

After installation, `amplituhedron.plugins.registry.discover_plugins()` finds the plugin through
the entry point group `amplituhedron.plugins`.

## Next steps

Replace the body of `_task` in `{module}.py` with your own computation, and review every line
before you share the plugin.
"""


def scaffold_plugin(description: str, client: SupportsComplete | None = None) -> dict[str, str]:
    """The files of a plugin skeleton for a description, as a mapping from file name to source.

    Parameters
    ----------
    description
        What the plugin is for, in plain words. Its first three words name the plugin.
    client
        The chat client. ``None`` returns the fixed template and makes no model call.

    Returns
    -------
    dict
        The module ``amp_<name>_plugin.py``, ``pyproject.toml`` and ``README.md``. Nothing is
        written to disk.

    Raises
    ------
    ValidationError
        If the description has no letters or digits.

    Warns
    -----
    UserWarning
        If the model's module fails :func:`check_plugin_source`; the template is returned instead.
    """
    if not isinstance(description, str):
        raise ValidationError("scaffold_plugin needs a description in words")
    words = [word[:12] for word in re.findall(r"[a-z0-9]+", description.lower())][:3]
    if not words:
        raise ValidationError("scaffold_plugin needs a description with letters or digits")
    name = "amp-" + "-".join(words)
    module_name = name.replace("-", "_") + "_plugin"
    summary = _summary(description)
    module = _MODULE.format(summary=summary, name=name)
    if client is not None:
        reply = run_copilot(
            _FEATURE,
            SCAFFOLD_PROMPT.name,
            {"description": summary, "module": module},
            client=client,
        )
        candidate = _code_of(reply.text)
        problems = check_plugin_source(candidate)
        if problems:
            warnings.warn(
                "the model's plugin module was rejected and the template is used: " + "; ".join(problems),
                UserWarning,
                stacklevel=2,
            )
        else:
            module = candidate
    return {
        f"{module_name}.py": module,
        "pyproject.toml": _PYPROJECT.format(name=name, summary=summary, module=module_name),
        "README.md": _README.format(name=name, summary=summary, module=module_name),
    }


def check_plugin_source(source: str) -> list[str]:
    r"""List what stops a module from being an acceptable plugin; an empty list means nothing.

    The source is parsed and never executed. It must pass
    :func:`~amplituhedron.ai.sandbox.check_source` with the imports of :data:`PLUGIN_MODULES`,
    assign string constants ``NAME`` (a simple identifier) and ``VERSION`` (not empty) at the
    top level, and define a top-level function ``register`` that takes the API object.

    Examples
    --------
    >>> check_plugin_source("NAME = 'demo'\nVERSION = '1'\ndef register(api):\n    pass")
    []
    >>> check_plugin_source("import os")[0]
    "line 1: import of 'os' is not allowed"
    """
    problems = check_source(source, allowed_modules=PLUGIN_MODULES)
    if any("syntax error" in problem for problem in problems):
        return problems
    tree = ast.parse(source)
    constants: dict[str, object] = {}
    registers = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value.value
        elif isinstance(node, ast.FunctionDef) and node.name == "register":
            registers = len(node.args.posonlyargs) + len(node.args.args) >= 1
    name = constants.get("NAME")
    if not isinstance(name, str) or not _PLUGIN_NAME.fullmatch(name):
        problems.append("the module must assign NAME, a simple identifier, as a string constant")
    version = constants.get("VERSION")
    if not isinstance(version, str) or not version.strip():
        problems.append("the module must assign VERSION, a non-empty string constant")
    if not registers:
        problems.append("the module must define a top-level function register(api)")
    return problems


def _summary(description: str) -> str:
    text = " ".join(description.replace("\\", " ").replace('"', "'").split())
    if len(text) > 200:
        text = text[:197].rstrip() + "..."
    return text if text.endswith((".", "!", "?")) else text + "."


def _code_of(text: str) -> str:
    fenced = _FENCE.search(text)
    return (fenced.group(1) if fenced else text).strip() + "\n"
