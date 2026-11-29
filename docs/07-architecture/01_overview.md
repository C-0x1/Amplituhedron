# Architecture overview

The laboratory is a set of sub-packages arranged in layers. The mathematical engines sit at the bottom, and the interfaces sit at the top. This page describes the layers, the way a computation moves through them, and the sizes of the sub-packages, which are counted from the source tree when the figures are rendered.

## The layers

The sub-packages are grouped into six layers. The foundation is `core`, which holds the exact arithmetic, the status labels, the validation and the configuration. The geometry layer holds the Grassmannian minors and positivity, the positroid cells and posets, the tree amplituhedron and the cluster quivers. Above it, the forms and physics layer computes canonical forms, spinors, twistors, amplitudes and polylogarithms. The methods layer holds the numerical precision and cross-checks, the algebraic ideals and the batched and parallel kernels. The research layer holds the experiments, the theorem catalogue, the reports, the figures and the dashboard, the interop writers and the plugins. The interfaces at the top are the Python facade, the command line, the REST server and the assistant.

The figure shows the six layers, each tile labelled with its sub-package and its count of public modules.

![Six stacked rows of labelled tiles, from Foundation at the bottom to Interfaces at the top](../_static/figures/architecture_layers.png)

The sub-packages of the library, grouped by role, with the number of public modules in each, so that the mathematical engines sit below the research tools and the interfaces.

The layering is a convention for reading the code: an engine should not import an interface, so the Python facade and the command line call the engines and not the other way round. The convention is stated here and in the figure. No test enforces the direction of the imports.

## Data flow

A computation moves through the layers in a fixed order. A positive matrix is sampled, its minors are classified exactly, the matrix is mapped into the amplituhedron, the canonical form of the image is evaluated, and the amplitude is read from the form. Each step carries the status of its result, so the chain can be read from its first line to its last.

![A four-card row: a 1 by 5 matrix, a polygon with a marked point, a shaded polygon, and the tree formula](../_static/figures/pipeline.png)

The chain of constructions the library implements, drawn for $k=1$ and $m=2$, where the amplituhedron is a polygon: a positive matrix $C$, its image $Y = CZ$, the canonical form of the polygon, and the amplitude read from the form, with the status printed under each step.

The steps pass ordinary Python values between them, such as lists of exact fractions. Each function can therefore be called on its own, as the examples in the other pages show.

## Module sizes

The module map counts the public modules of each sub-package from the source tree. The counts change as the library grows, so the figure reads them from the tree each time `python scripts/make_figures.py` renders it, and no count is typed in by hand.

![Horizontal bars, one per sub-package, sorted from largest to smallest, each labelled with its count](../_static/figures/module_map.png)

The number of public modules in each sub-package, counted from the source tree, where each module is at most 400 lines and has a test file of its own.

## Checking the layers in code

The package manifest lists every sub-package by name, and the names can be checked directly. The example below reads the manifest, which is built from the installed package and not from a stored list:

```python
>>> from amplituhedron.ai.manifest import capability_manifest
>>> names = [package["name"] for package in capability_manifest()["packages"]]
>>> all(name in names for name in ("amplituhedron.core", "amplituhedron.grassmannian", "amplituhedron.cli"))
True

```

## Status

The layering and the module counts are facts about the source tree and carry no mathematical status. The values in the pipeline figure carry the statuses printed in it. The definition of the amplituhedron follows [ArkaniHamedTrnka2014], the map in step 2 is a theorem for $m = 1$ [KarpWilliams2019] and for $m = 2$ [ParisiShermanBennettWilliams2023], and the reading of the amplitude is a theorem for $k = 1$ and conjectural for larger $k$. The API pages for this page are {doc}`status <../api/generated/amplituhedron.core.status>` and {doc}`manifest <../api/generated/amplituhedron.ai.manifest>`. The related notebook is `notebooks/01_mathematical_foundations.ipynb`.
