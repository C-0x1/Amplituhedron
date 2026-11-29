# Testing and continuous integration

The laboratory is tested at several levels: unit tests for each module, meta tests that check the structure and conventions of the code, tests of the notebook sources, and the documentation build with its doctests. A single script runs each kind of check, and a continuous-integration workflow runs the same kinds of check on every change.

## Test categories

The tests are arranged in folders. The unit tests live in `tests/unit`, in one folder per sub-package, and each module has its tests in a file of its own. The meta tests in `tests/meta` check the structure of the code: each module has a module docstring and a literal list of its public names, no module is longer than the limit the conventions set, and each package folder has an initialisation file. The tests in `tests/notebooks` check the sources of the notebooks.

```python
>>> from pathlib import Path
>>> import amplituhedron
>>> root = Path(amplituhedron.__file__).resolve().parents[2]
>>> {"meta", "notebooks", "unit"} <= {p.name for p in (root / "tests").iterdir() if p.is_dir()}
True

```

The documentation pages are tested as well. Each doctest in these pages is run by the test suite, so an example that no longer matches the library fails the documentation check.

## The check script

The file `scripts/check.py` provides one command for each kind of check. The commands are `lint`, which runs the linter and the formatter's check, `types`, which runs the static type checker, `tests`, which runs the test suite with coverage, `docs`, which builds the documentation with warnings treated as errors, `notebooks`, which runs the notebooks, `package`, which builds and checks the distribution, and `js`, which tests the JavaScript client:

```python
>>> script = (root / "scripts" / "check.py").read_text(encoding="utf-8")
>>> all(name in script for name in ("lint", "types", "tests", "docs", "notebooks", "package", "js"))
True

```

The test command runs with a coverage requirement of 80 percent, and the run fails when the coverage is lower.

## The workflow jobs

The continuous-integration workflow is the file `.github/workflows/ci.yml`. It has one job for each kind of check, and the JavaScript client has its own job, named `js-sdk`. The tests run on Python 3.11, 3.12, 3.13 and 3.14. The example reads the job names from the `jobs` section of the file:

```python
>>> import re
>>> workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
>>> re.findall(r"^  ([a-z-]+):$", workflow.split("\njobs:", 1)[1], flags=re.MULTILINE)
['lint', 'tests', 'notebooks', 'docs', 'package', 'js-sdk']

```

The workflow sets `MPLBACKEND` to `Agg` and `PYTHONHASHSEED` to `0`, and the check script also sets `AMPLITUHEDRON_STATIC` to `1`. These settings make a run on one machine comparable with a run on another, because the plotting does not need a display and the order of hashed collections is fixed.

## Status

The checks are exact: each one either passes or fails, and none of them reports a mathematical statement. The coverage figure is a measurement of the test suite and not a claim about the mathematics. The related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
