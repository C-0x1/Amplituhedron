# Installation

Amplituhedron needs Python 3.11 or newer. The core depends only on NumPy, SciPy, SymPy, mpmath, NetworkX,
Matplotlib, Plotly and ipywidgets, all of which install from wheels on x86-64 and ARM64 Linux.

## Ubuntu

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip git
git clone https://github.com/OWNER/Amplituhedron.git
cd Amplituhedron
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[all]"
```

Check the installation:

```bash
amplituhedron --version
amplituhedron features
```

From Python:

```python
>>> import amplituhedron
>>> isinstance(amplituhedron.__version__, str)
True

```

## Optional extras

Install only what you need with `pip install -e ".[extra1,extra2]"`.

| Extra | Adds | Used for |
|---|---|---|
| `jupyter` | JupyterLab, ipykernel, nbformat, nbclient, jupytext | the research notebooks |
| `ml` | scikit-learn | optional machine-learning helpers |
| `accel` | JAX | optional accelerated batched minors |
| `exact` | python-flint | faster exact determinants |
| `viz3d` | PyVista | optional 3D meshes |
| `server` | FastAPI, uvicorn, httpx | the REST API |
| `dev` | pytest, hypothesis, ruff, mypy, build, twine | development and testing |
| `docs` | Sphinx, MyST, furo | building this documentation |
| `all` | jupyter, ml, server, dev, docs | everything commonly needed |

Every optional feature degrades gracefully: without its extra, the function raises a clear error that names the
extra to install, and the rest of the package keeps working.

## Notebooks

```bash
jupyter lab notebooks/
```

## Running the checks

```bash
python scripts/check.py all     # lint, types, tests with doctests, documentation
python scripts/check.py full    # the above plus notebook execution and the package build
```

These are the same commands that continuous integration runs.
