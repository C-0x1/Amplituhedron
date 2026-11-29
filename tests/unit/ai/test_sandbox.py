"""The sandbox: a static check of the source, then a restricted run in a separate interpreter."""

from __future__ import annotations

import pytest

from amplituhedron.ai import sandbox
from amplituhedron.ai.sandbox import ALLOWED_MODULES, FORBIDDEN_NAMES, check_source, run_restricted
from amplituhedron.core.errors import ValidationError


def test_an_import_outside_the_allow_list_is_rejected():
    assert check_source("import os") == ["line 1: import of 'os' is not allowed"]
    assert check_source("from os import path")
    assert check_source("import math, subprocess") == ["line 1: import of 'subprocess' is not allowed"]
    assert check_source("from . import sibling")


def test_dunder_attribute_access_is_rejected():
    assert check_source("x = (1).__class__") == ["line 1: access to the attribute '__class__' is not allowed"]
    assert check_source("y = [].__class__.__mro__")


def test_the_allowed_imports_are_accepted():
    assert check_source("from fractions import Fraction") == []
    assert check_source("import math\nimport itertools\nimport amplituhedron.positroids") == []
    assert ALLOWED_MODULES == ("amplituhedron", "math", "fractions", "itertools")


@pytest.mark.parametrize("name", sorted(FORBIDDEN_NAMES))
def test_every_forbidden_builtin_is_rejected_even_without_a_call(name):
    assert check_source(f"f = {name}") == [f"line 1: use of {name!r} is not allowed"]


def test_the_named_dangerous_calls_are_rejected():
    for call in ("exec('1')", "eval('1')", "open('f')", "compile('1', 'f', 'eval')", "globals()"):
        assert check_source(call), call


def test_a_dunder_name_is_rejected_unless_it_is_harmless():
    assert check_source("__import__('os')") == ["line 1: use of the name '__import__' is not allowed"]
    assert check_source("__all__ = ['x']\nx = __name__") == []


def test_a_loop_that_is_always_true_needs_a_way_out():
    assert check_source("while True:\n    pass") == [
        "line 1: a loop that is always true needs a break, return or raise"
    ]
    assert check_source("while 1:\n    for i in range(3):\n        break") != []
    assert check_source("n = 0\nwhile True:\n    n += 1\n    if n > 3:\n        break") == []
    assert check_source("def f():\n    while True:\n        return 1") == []
    assert check_source("while True:\n    try:\n        pass\n    finally:\n        raise ValueError") == []
    assert check_source("while True:\n    def inner():\n        return 1") != []


def test_a_module_re_exported_by_the_laboratory_is_rejected_by_the_check():
    assert check_source("from amplituhedron.ai.sandbox import os") == [
        "line 1: import of the name 'os' is not allowed"
    ]
    source = "from amplituhedron.ai import sandbox\nrun = sandbox.subprocess.run"
    assert check_source(source) == ["line 2: access to the attribute 'subprocess' is not allowed"]
    assert check_source("x = [3, 1].copy()") == []


def test_a_module_imported_through_the_laboratory_is_refused_at_run_time():
    report = run_restricted("from amplituhedron.ai.sandbox import json", timeout=60.0)
    assert report["violations"] == []
    assert report["error"].startswith("ImportError: import of the module 'json'")


def test_a_syntax_error_is_reported_as_a_problem():
    (problem,) = check_source("x = (")
    assert problem.startswith("line 1: syntax error")


def test_the_allow_list_of_modules_can_be_widened_by_the_caller():
    assert check_source("import typing", allowed_modules=(*ALLOWED_MODULES, "typing")) == []


def test_problems_are_ordered_by_line_and_not_repeated():
    problems = check_source("import os\nx = eval\ny = eval")
    assert problems == [
        "line 1: import of 'os' is not allowed",
        "line 2: use of 'eval' is not allowed",
        "line 3: use of 'eval' is not allowed",
    ]


def test_source_that_is_not_text_is_refused():
    with pytest.raises(ValidationError):
        check_source(42)  # type: ignore[arg-type]


def test_the_repr_of_result_is_returned():
    report = run_restricted("result = 1 + 1")
    assert report["result"] == "2"
    assert report["ok"] is True
    assert report["stdout"] == ""
    assert report["violations"] == []
    assert report["timed_out"] is False
    assert report["error"] is None
    assert report["seconds"] >= 0.0


def test_printed_output_is_captured_and_exact_arithmetic_is_available():
    source = "from fractions import Fraction\nprint('half is', Fraction(1, 2))\nresult = Fraction(1, 2) + 1"
    report = run_restricted(source)
    assert report["stdout"] == "half is 1/2\n"
    assert report["result"] == "Fraction(3, 2)"


def test_the_laboratory_can_be_imported_inside_the_sandbox():
    source = "from amplituhedron.positroids.enumeration import count_cells\nresult = count_cells(2, 4)"
    report = run_restricted(source, timeout=60.0)
    assert report["error"] is None
    assert report["result"] == "33"


def test_an_infinite_loop_times_out_and_the_timeout_is_reported():
    report = run_restricted("n = 0\nwhile n < 1:\n    pass", timeout=1.0)
    assert report["timed_out"] is True
    assert report["ok"] is False
    assert report["error"] == "timed out after 1 s"
    assert report["seconds"] >= 1.0


def test_a_violation_is_reported_and_the_source_is_not_run():
    report = run_restricted("import os\nresult = 1")
    assert report["violations"] == ["line 1: import of 'os' is not allowed"]
    assert report["ok"] is False
    assert report["result"] is None
    assert "not run" in report["error"]


def test_an_error_in_the_code_is_reported_and_not_raised():
    report = run_restricted("result = 1 / 0")
    assert report["ok"] is False
    assert report["error"].startswith("ZeroDivisionError")
    assert report["result"] is None


def test_a_builtin_outside_the_allow_list_is_undefined_at_run_time():
    report = run_restricted("result = type(3)")
    assert report["error"].startswith("NameError")


def test_a_class_can_be_defined_inside_the_sandbox():
    source = "class Pair:\n    def total(self):\n        return 3\nresult = Pair().total()"
    assert run_restricted(source)["result"] == "3"


def test_long_output_is_cut_and_flagged():
    report = run_restricted("print('x' * 100)\nresult = 'y' * 100", max_output=10)
    assert report["stdout"] == "x" * 10
    assert len(report["result"]) == 10
    assert report["truncated"] is True


def test_a_run_that_ends_without_a_report_is_described(monkeypatch):
    monkeypatch.setattr(sandbox, "_RUNNER", "import sys\nsys.stderr.write('boom\\n')\nsys.exit(3)")
    report = run_restricted("result = 1")
    assert report["ok"] is False
    assert report["error"] == "the sandbox ended without a report (exit code 3): boom"


def test_the_environment_of_the_child_keeps_no_secret(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("PATH", "/usr/bin")
    environment = sandbox._environment()
    assert "OPENAI_API_KEY" not in environment
    assert environment["PATH"] == "/usr/bin"


@pytest.mark.parametrize("arguments", [{"timeout": 0}, {"timeout": True}, {"max_output": -1}])
def test_invalid_limits_are_refused(arguments):
    with pytest.raises(ValidationError):
        run_restricted("result = 1", **arguments)
