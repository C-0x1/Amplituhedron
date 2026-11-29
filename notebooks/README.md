# Notebooks

The notebooks are a guided tour of the laboratory, from the positive Grassmannian to amplitudes. Each one explains the mathematics, calls the public API, checks its key results with `assert`, and ends with observations and references.

## Naming scheme

| Location | Content |
| --- | --- |
| `notebooks/src/NN_topic.py` | The source of notebook `NN`, a Jupytext percent script. **Edit this file.** |
| `notebooks/NN_topic.ipynb` | The generated, executed notebook. Do not edit it by hand. |

Notebooks are numbered consecutively from `01`, and each links to the previous and the next one.

## Structure of every notebook

1. Title, objectives, prerequisites and the status legend.
2. Four to seven sections of mathematics followed by code.
3. **Validation**: cells that assert the key exact results.
4. **Observations**: theorems used, exact computations, numerical evidence and open questions, kept apart.
5. **References**, produced from the bibliography of the library.

Every result carries its status label (theorem, exact, certified, numeric, experimental, conjectural), and every projected plot keeps its disclaimer.

## Open the notebooks

```bash
pip install -e ".[jupyter]"
jupyter lab notebooks/
```

The sources can also be opened directly as notebooks when Jupytext is installed.

## Build the notebooks

```bash
python scripts/build_notebooks.py             # convert and execute every notebook
python scripts/build_notebooks.py --only 03   # one notebook
python scripts/build_notebooks.py --check     # execute everything in memory, write nothing
python scripts/build_notebooks.py --no-execute
```

The builder runs each notebook with the `python3` kernel in this directory, with `AMPLITUHEDRON_STATIC=1` (widgets fall back to static output) and `MPLBACKEND=Agg`. Seeds are fixed, no notebook uses the network, and each runs in under a minute. When the assistant appears, it uses the offline mock provider, so no API key is needed.

`python scripts/check.py notebooks` runs the `--check` mode, and `tests/notebooks/` holds fast structural tests.
