# Verify and publish

This page is a copy-paste guide for Ubuntu 24.04 or newer. It installs the laboratory from a fresh copy,
runs every check that the continuous-integration workflow runs, tests the assistant against a real
provider with your own API key, and publishes the repository. Each block says what success looks like and
what to do when it fails.

## 1. System packages

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip git unzip curl nodejs
```

Success: the command ends without an error, and `python3 --version` prints 3.11 or newer. Node.js is
only used for the tests of the JavaScript client, which need Node 20 or newer and are skipped with a
message when an older Node is installed. If a package cannot be found, run `sudo apt-get update` again.

## 2. Unpack and install

```bash
unzip -q Amplituhedron.zip && cd Amplituhedron
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[all]"
```

If you cloned the repository, replace the first line with `cd Amplituhedron`. Success:
`amplituhedron --version` prints the version. If the command is not found, activate the environment
again with `source .venv/bin/activate`. For anything else run `amplituhedron info`, which lists the
installed packages, and `amplituhedron doctor`, which runs a few self-checks and names the one that fails.

## 3. Verify everything

```bash
bash scripts/verify.sh
```

Success: the last line is `ALL CHECKS PASSED`. The script runs the linter, the type checker, the test
suite with coverage, the documentation build, the JavaScript tests, the notebooks and the package build,
then the functional self-test `amplituhedron verify`. It stops at the first step that fails, and the lines
above the failure name the command to run again on its own, for example `python scripts/check.py tests`.
Without an API key the third step prints `SKIPPED`, which is not a failure.

The self-test can also be run alone. It needs no network and no key, prints one `PASS` or `FAIL` line
per item and ends with `SELF-TEST PASSED`:

```bash
amplituhedron verify
```

## 4. Live test with an OpenAI key

```bash
export OPENAI_API_KEY="paste-your-key-here"
amplituhedron ai models
amplituhedron verify --live
amplituhedron ai ask "How many positroid cells does the non-negative Grassmannian Gr(2,5) have?"
```

Success: `amplituhedron ai models` lists the models of the provider and marks the selected one;
`amplituhedron verify --live` ends with `LIVE CHECK PASSED` and `SELF-TEST PASSED`; and the answer to
the question contains 131, begins with the line `> Status: VERIFIED by computation`, and lists the tool
call `count_cells(k=2, n=5)` under **Evidence**. The live check sends a few small requests, so it costs
a few hundred tokens. The key is read from the environment and is never printed.

If a step fails, its `FAIL` line carries the provider's message. A rejected key names the variable to
check; a model that is not available to your account can be replaced with
`export AMPLITUHEDRON_AI_MODEL=<a model from the list>`. `amplituhedron info` shows the provider and the
model in use and whether the key variable is set. The same commands work with `ANTHROPIC_API_KEY` and
`XAI_API_KEY`.

## 5. Open the notebooks

```bash
jupyter lab notebooks/
```

Success: JupyterLab opens in the browser and lists the 22 notebooks; open one and choose *Run All Cells*.
If the browser does not open, copy the address that the command prints. If a cell fails, run
`amplituhedron doctor` in a terminal of the same environment.

## 6. Publish and watch the workflow

Install the GitHub CLI and sign in once with `sudo apt-get install -y gh && gh auth login`. Then replace
`YOUR_USER` with your GitHub account name and run:

```bash
grep -rl "OWNER" --include="*.md" --include="*.toml" --include="*.cff" --include="*.py" . | xargs sed -i "s/OWNER/YOUR_USER/g"
git init -b main && git add -A && git commit -q -m "Amplituhedron 0.1.0"
gh repo create Amplituhedron --public --source=. --remote=origin --push
gh run watch --exit-status
```

Success: `gh run watch --exit-status` follows the workflow and returns 0 only when every job is green.
If it asks which run to watch, choose the most recent one. If a job fails, `gh run view --log-failed`
prints the failing step; run the matching command locally, for example `python scripts/check.py docs`,
fix the cause, commit and push again.

## Status

The self-test compares exact values: the cell count 33 of the non-negative Grassmannian $\mathrm{Gr}(2,4)$
[Postnikov2006] and the benchmark values of the benchmark library, each of which carries its own status.
The live check tests the connection to a provider and the tool-calling loop; it does not establish any
mathematical statement. The API page of the live check is
{doc}`live_check <../api/generated/amplituhedron.ai.live_check>`.
