#!/usr/bin/env bash
# One-command verification: everything the workflow runs, plus a functional self-test.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$1"; }
step "1/3 Static checks, tests, documentation, JavaScript SDK, notebooks, package build"
python scripts/check.py full
step "2/3 Command-line self-test"
amplituhedron --version
amplituhedron verify
step "3/3 Live assistant check"
if [ -n "${OPENAI_API_KEY:-}${ANTHROPIC_API_KEY:-}${XAI_API_KEY:-}" ]; then
  amplituhedron verify --live
else
  echo "SKIPPED: no API key set (export OPENAI_API_KEY=... to include the live check)"
fi
echo
echo "ALL CHECKS PASSED"
