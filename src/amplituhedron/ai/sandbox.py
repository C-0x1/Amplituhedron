"""A restricted runner for short pieces of model-written code.

Two layers work together. :func:`check_source` reads the syntax tree and refuses code that
imports anything outside a short allow-list, touches a dunder attribute, names a dangerous
builtin, or loops on a constant true test with no way out. :func:`run_restricted` then runs
accepted code in a separate interpreter started with ``python -I``, in a temporary working
directory, with a scrubbed environment, an allow-list of builtins and a time limit.

The static check is a filter for honest mistakes and obvious misuse. It is not a security
boundary against a determined adversary: sandboxed code may call the laboratory, and some
laboratory functions write files. Code from an untrusted source therefore still needs review
before it is run, here or anywhere else.

Examples
--------
>>> check_source("from fractions import Fraction")
[]
>>> check_source("import os")
["line 1: import of 'os' is not allowed"]
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from amplituhedron.core.errors import ValidationError

__all__ = [
    "ALLOWED_MODULES",
    "BLOCKED_MODULE_NAMES",
    "FORBIDDEN_NAMES",
    "SAFE_BUILTINS",
    "check_source",
    "run_restricted",
]
__features__ = ("AI50",)

ALLOWED_MODULES: tuple[str, ...] = ("amplituhedron", "math", "fractions", "itertools")
"""The top-level modules that sandboxed code may import."""

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)
"""Builtin names that sandboxed code may not mention, even without calling them."""

BLOCKED_MODULE_NAMES: frozenset[str] = frozenset(
    {
        "builtins",
        "ctypes",
        "importlib",
        "inspect",
        "io",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "posix",
        "pty",
        "runpy",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
    }
)
"""Module names that may not be reached as an attribute or imported through an allowed package."""

SAFE_BUILTINS: tuple[str, ...] = (
    "ArithmeticError",
    "AssertionError",
    "Exception",
    "IndexError",
    "KeyError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
)
"""The builtins that exist inside the sandbox. Every other builtin name is undefined there."""

_HARMLESS_DUNDERS = frozenset({"__all__", "__doc__", "__name__", "__version__"})
_KEPT_VARIABLES = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)

_RUNNER = r"""
import builtins, contextlib, io, json, sys, time
payload = json.loads(sys.stdin.read())
for entry in payload["paths"]:
    if entry not in sys.path:
        sys.path.append(entry)
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (payload["cpu"], payload["cpu"]))
except Exception:
    pass
allowed = tuple(payload["modules"])
real_import = builtins.__import__
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in allowed:
        raise ImportError("import of %r is not allowed in the sandbox" % name)
    module = real_import(name, globals, locals, fromlist, level)
    for item in fromlist or ():
        value = getattr(module, item, None)
        if isinstance(value, type(sys)) and value.__name__.split(".")[0] not in allowed:
            raise ImportError("import of the module %r through %r is not allowed" % (item, name))
    return module
safe = {name: getattr(builtins, name) for name in payload["builtins"]}
safe["__import__"] = guarded_import
safe["__build_class__"] = builtins.__build_class__
namespace = {"__builtins__": safe, "__name__": "__sandbox__"}
buffer = io.StringIO()
error = None
start = time.perf_counter()
try:
    with contextlib.redirect_stdout(buffer):
        exec(compile(payload["source"], "<sandbox>", "exec"), namespace)
except BaseException as exc:
    error = "%s: %s" % (type(exc).__name__, exc)
seconds = time.perf_counter() - start
result = None
if error is None and "result" in namespace:
    try:
        result = repr(namespace["result"])
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
report = {"stdout": buffer.getvalue(), "result": result, "error": error, "seconds": seconds}
sys.__stdout__.write(json.dumps(report))
"""


def check_source(source: str, allowed_modules: Iterable[str] = ALLOWED_MODULES) -> list[str]:
    """List the sandbox rules that a piece of source code breaks; an empty list means none.

    Parameters
    ----------
    source
        Python source code. It is parsed and never executed.
    allowed_modules
        The top-level modules that may be imported.

    Returns
    -------
    list of str
        One line for each problem, ordered by line number: an import outside the allow-list
        (relative imports included), an attribute or name with two leading and two trailing
        underscores, a name in :data:`FORBIDDEN_NAMES`, a name in :data:`BLOCKED_MODULE_NAMES`
        reached as an attribute or imported from an allowed package, a ``while`` loop whose test
        is a constant true value and whose body has no ``break``, ``return`` or ``raise``, or a
        syntax error.

    Raises
    ------
    ValidationError
        If the source is not a string.

    Examples
    --------
    >>> check_source("x = (1).__class__")
    ["line 1: access to the attribute '__class__' is not allowed"]
    """
    if not isinstance(source, str):
        raise ValidationError("check_source needs the source code as a string")
    allowed = tuple(allowed_modules)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"line {exc.lineno or 0}: syntax error: {exc.msg}"]
    found: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    found.add((line, f"import of {alias.name!r} is not allowed"))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level or module.split(".")[0] not in allowed:
                found.add((line, f"import of {'.' * node.level + module!r} is not allowed"))
            for alias in node.names:
                if alias.name in BLOCKED_MODULE_NAMES:
                    found.add((line, f"import of the name {alias.name!r} is not allowed"))
        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr) or node.attr in BLOCKED_MODULE_NAMES:
                found.add((line, f"access to the attribute {node.attr!r} is not allowed"))
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                found.add((line, f"use of {node.id!r} is not allowed"))
            elif _is_dunder(node.id) and node.id not in _HARMLESS_DUNDERS:
                found.add((line, f"use of the name {node.id!r} is not allowed"))
        elif isinstance(node, ast.While) and _always_true(node.test) and not _has_exit(node.body, False):
            found.add((line, "a loop that is always true needs a break, return or raise"))
    return [f"line {line}: {text}" for line, text in sorted(found)]


def run_restricted(source: str, timeout: float = 5.0, max_output: int = 4000) -> dict[str, Any]:
    """Run source code in a separate, restricted interpreter and report what happened.

    The source is checked with :func:`check_source` first, and is not run when it breaks a rule.
    Accepted source runs under ``python -I`` in a temporary working directory, with only
    :data:`SAFE_BUILTINS` defined, imports limited to :data:`ALLOWED_MODULES`, and an
    environment that keeps no variable other than the search path, the locale and the temporary
    folder. Violations, errors in the code and timeouts are reported in the returned dictionary
    and are never raised.

    Parameters
    ----------
    source
        The code to run. If it assigns a variable named ``result``, its ``repr`` is returned.
    timeout
        The time limit in seconds for the whole run, including the start of the interpreter.
    max_output
        The largest number of characters kept from the printed output and from the ``repr``.

    Returns
    -------
    dict
        ``ok`` (the code ran to the end without an error), ``stdout``, ``result`` (the ``repr``
        of ``result``, or ``None``), ``seconds`` (the time spent in the code, or the time
        waited when the run did not finish), ``timed_out``, ``violations``, ``error`` (a
        message, or ``None``) and ``truncated`` (output was cut to ``max_output``).

    Raises
    ------
    ValidationError
        If the timeout is not positive or ``max_output`` is negative.

    Examples
    --------
    >>> run_restricted("import os")["violations"]
    ["line 1: import of 'os' is not allowed"]
    """
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
        raise ValidationError("timeout must be a positive number of seconds")
    if isinstance(max_output, bool) or not isinstance(max_output, int) or max_output < 0:
        raise ValidationError("max_output must be a non-negative integer")
    report: dict[str, Any] = {
        "ok": False,
        "stdout": "",
        "result": None,
        "seconds": 0.0,
        "timed_out": False,
        "violations": check_source(source),
        "error": None,
        "truncated": False,
    }
    if report["violations"]:
        report["error"] = "the source was not run because it breaks the sandbox rules"
        return report
    payload = json.dumps(
        {
            "source": source,
            "paths": _search_paths(),
            "cpu": math.ceil(timeout) + 1,
            "modules": list(ALLOWED_MODULES),
            "builtins": list(SAFE_BUILTINS),
        }
    )
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="amplituhedron-sandbox-") as folder:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=folder,
                env=_environment(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            report["timed_out"] = True
            report["seconds"] = time.perf_counter() - start
            report["error"] = f"timed out after {timeout:g} s"
            return report
    try:
        child = json.loads(done.stdout)
    except ValueError:
        report["seconds"] = time.perf_counter() - start
        detail = _last_line(done.stderr)
        report["error"] = f"the sandbox ended without a report (exit code {done.returncode}){detail}"
        return report
    stdout, result = str(child["stdout"]), child["result"]
    report["truncated"] = len(stdout) > max_output or (result is not None and len(result) > max_output)
    report["stdout"] = stdout[:max_output]
    report["result"] = None if result is None else result[:max_output]
    report["seconds"] = float(child["seconds"])
    report["error"] = child["error"]
    report["ok"] = child["error"] is None
    return report


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _always_true(test: ast.expr) -> bool:
    return isinstance(test, ast.Constant) and bool(test.value)


def _has_exit(body: Sequence[ast.AST], nested: bool) -> bool:
    for node in body:
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, (ast.Return, ast.Raise)):
            return True
        if isinstance(node, ast.Break) and not nested:
            return True
        inner = nested or isinstance(node, _LOOPS)
        blocks = [getattr(node, name, None) or [] for name in ("body", "orelse", "finalbody")]
        blocks += [handler.body for handler in getattr(node, "handlers", [])]
        blocks += [case.body for case in getattr(node, "cases", [])]
        if any(_has_exit(block, inner) for block in blocks):
            return True
    return False


def _search_paths() -> list[str]:
    here = Path.cwd().resolve()
    paths = []
    for entry in sys.path:
        if entry and Path(entry).exists() and Path(entry).resolve() != here:
            paths.append(entry)
    return paths


def _environment() -> dict[str, str]:
    return {name: os.environ[name] for name in _KEPT_VARIABLES if name in os.environ}


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return f": {lines[-1][:200]}" if lines else ""
