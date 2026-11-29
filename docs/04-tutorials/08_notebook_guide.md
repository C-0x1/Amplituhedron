# Guide to the 22 notebooks

The laboratory ships twenty-two notebooks in the `notebooks` folder. They follow the mathematics from the Grassmannian to research analysis, and each one explores a topic that the documentation states precisely. This page lists them with their objectives and the other notebooks that each one mentions in its text.

## Counting the notebooks

The folder is found from the installed package, so the count below works for an editable install from the repository:

```python
>>> from pathlib import Path
>>> import amplituhedron
>>> root = Path(amplituhedron.__file__).resolve().parents[2]
>>> len(list((root / "notebooks").glob("*.ipynb")))
22

```

## The notebooks

| No. | Notebook | Objective | Mentions notebooks |
|---|---|---|---|
| 01 | Mathematical foundations | Glossary entries, each with an example and its references | 5 |
| 02 | Grassmannian matrix construction | Representatives, charts, rank and minors | 1 |
| 03 | Positivity and minor verification | Classify a matrix by its maximal minors | 1 |
| 04 | Positive external data | Build and validate the external data $Z$ | 1, 2 |
| 05 | The amplituhedron map | Compute $Y = CZ$ and test membership | 1, 2 |
| 06 | Geometric boundary exploration | Faces of the cyclic polytope and Gale's evenness condition | 1, 7 |
| 07 | Triangulations and cell decompositions | Enumerate cells, f-vectors and triangulations | 1, 2 |
| 08 | Canonical forms | Residues, canonical functions and independence | 1, 7 |
| 09 | Scattering amplitudes | Spinors, Parke–Taylor and identities | 1, 8 |
| 10 | Numerical validation and experiments | Precision sweeps, conditioning and cross-validation | 1, 2, 3 |
| 11 | Interactive visualisation | Design rules and the figure toolkit | 1, 7 |
| 12 | Research results and analysis | The experiment registry and reports | 1, 7 |
| 13 | Advanced positive geometry | Codimension, incidence and boundary stratification | 1, 4, 5, 6, 8 |
| 14 | Triangulations and form reconstruction | Fan and BCFW triangulations of the cyclic polytope | 1, 7, 9 |
| 15 | Momentum twistors and kinematics | Dual coordinates and twistor brackets | 1, 4, 9 |
| 16 | Symbolic integration and differential equations | Polylogarithm identities and integration | 1, 10 |
| 17 | Cluster algebras and amplituhedron connections | Quivers, mutation and cluster counts | 1, 3, 16 |
| 18 | Singularities, factorisation and Landau analysis | Soft limits, residues and thresholds | 1, 8, 9, 16 |
| 19 | Algebraic and numerical methods | The Plücker ideal and numerical geometry | 1, 7, 10 |
| 20 | High-performance computational geometry | Batched minors and parallel maps | 1, 2, 3, 13 |
| 21 | Research data mining and pattern discovery | Datasets with content hashes and pattern search | 1, 7 |
| 22 | Independent verification and benchmarking | Cross-validation across independent methods | 1, 5, 6, 8, 10, 17 |

The last column lists the notebook numbers that each notebook's text mentions. These mentions are cross-references in the notebook prose, and they show which notebooks each one is meant to be read with. They are not a formal dependency, and every notebook runs on its own.

## Running the notebooks

Each notebook needs the installed package, which the first tutorial installs with `pip install -e ".[all]"`. The notebooks that call the assistant use the offline mock provider unless an API key is set in the environment, so they run without a network connection. The file `notebooks/README.md` in the repository describes the notebooks in the same order.

## Status

The notebooks show exact computations, numerical studies with stated precision, and experiments whose status the library records. The notebooks are the place to explore these results interactively, while the pages of this documentation state them precisely. The API page for the status labels is {doc}`status <../api/generated/amplituhedron.core.status>`.
