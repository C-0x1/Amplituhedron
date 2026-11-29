# Contributing to Amplituhedron

Thank you for helping to improve the laboratory. Contributions of mathematics, code, documentation, notebooks and
bug reports are all welcome.

## Set up

```bash
git clone https://github.com/OWNER/Amplituhedron.git
cd Amplituhedron
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
python scripts/check.py all
```

`python scripts/check.py all` runs exactly what continuous integration runs: lint and formatting (ruff), type
checking (mypy), the test-suite with doctests and coverage (pytest), the documentation build with warnings treated
as errors (Sphinx) and the JavaScript SDK tests. `python scripts/check.py full` adds notebook execution and the
package build.

## How the code base is organised

- **One small module per file**, at most 400 lines, with a module docstring and a literal `__all__`.
- **One unit-test file per module** at the mirrored path: `src/amplituhedron/<pkg>/<name>.py` is tested by
  `tests/unit/<pkg>/test_<name>.py`.
- **Nothing is registered by hand.** Public names, catalogue features (`__features__ = ("R02",)`), assistant tools,
  command-line commands, REST routes, gallery figures and documentation pages are discovered automatically, so a new
  file never requires editing a shared one.
- **Optional dependencies are imported inside functions** and raise `OptionalDependencyError` when missing.

## Mathematical standards

- **Exact first.** Core mathematics is computed with `fractions.Fraction`; floating-point and multi-precision twins
  live in `numerical/` and `hpc/` and say so.
- **Literature conventions.** Column and particle labels are 1-based; subsets are sorted tuples; see
  `docs/01-start/02_conventions.md`.
- **Every result states its status**: theorem, exact, certified, numeric, experimental or conjectural. Numerical
  evidence is never presented as proof.
- **Cite sources** with keys from the reference database, and give every public function a numpy-style docstring
  with a deterministic example where the output is short and exact.
- **Cross-check where possible.** An independent second algorithm registered with the cross-validation registry is
  worth more than a longer test.

## Pull requests

1. Open an issue first for anything larger than a small fix.
2. Keep each pull request focused: one module and its tests is ideal.
3. Run `python scripts/check.py all` before pushing.
4. Describe the mathematics, the validation strategy and the status of every new statement in the description.
