# Command line

The `amplituhedron` command gives access to the laboratory from a terminal. Each command has a help page, every command accepts a `--json` option for machine-readable output where it is useful, and each example on this page prints exactly what is shown. The commands are grouped by the part of the laboratory they serve.

## Grassmannians

The command `grassmannian` has three actions. `classify` decides whether a matrix is totally positive, totally nonnegative or neither, `minors` lists its maximal minors and `sample` draws a random totally nonnegative point. A matrix is written as rows separated by semicolons, with entries separated by commas:

```python
>>> from amplituhedron.cli import main
>>> _ = main(["grassmannian", "classify", "--matrix", "1,0,-1,-2;0,1,3,4"])
totally-positive
>>> _ = main(["grassmannian", "minors", "--matrix", "1,0,-1;0,1,2"])
1,2: 1
1,3: 2
2,3: 1

```

## Cells

The command `cells` has three actions. `count` gives the number of positroid cells for a rank and a number of columns, `list` prints the affine window of every cell and `info` describes one cell from its window:

```python
>>> _ = main(["cells", "count", "--k", "2", "--n", "5"])
131
>>> _ = main(["cells", "info", "--k", "2", "--n", "5", "--cell", "3,4,5,6,7"])
cell in Gr(2, 5) with window 3, 4, 5, 6, 7
dimension 6; length 0 (codimension in Gr(2, 5))
loops [], coloops []

```

## Trees

The command `tree` has two actions. `map` computes the image $Y = CZ$ of a totally nonnegative matrix $C$ for the moment-curve data, and `membership` decides whether a point lies in the amplituhedron. For $k=1$ and $m=2$ the membership report of the point $(4,6,14)$ is `inside`, and its status is a theorem:

```python
>>> _ = main(["tree", "map", "--k", "1", "--n", "4", "--m", "2", "--matrix", "1,1,1,1"])
4, 6, 14
>>> _ = main(["tree", "membership", "--k", "1", "--n", "4", "--m", "2", "--matrix", "4,6,14"])
inside the amplituhedron
status: theorem (sign-flip conditions for m = 2)

```

## Forms

The command `forms` has two actions. `polygon` evaluates the canonical function of a convex polygon at a point, and `m2` evaluates the $m=2$ canonical function at a point of the amplituhedron. The polygon is given by its vertices in counter-clockwise order:

```python
>>> _ = main(["forms", "polygon", "--points", "0,0;2,0;2,2;0,2", "--at", "0.5,0.7"])
canonical function at (0.5,0.7): 1600/273
the point is inside the polygon
status: theorem (sum of simplex functions over a fan triangulation)

```

## Assistant, experiments and information

The command `ai` has five actions: `ask` answers a question with the graded tools, `explain-cell` explains a cell from its affine window, `models` lists the models of the configured provider, `budget` shows the spending limits and `mcp` serves the tools over the Model Context Protocol. The command `experiment` has four actions: `run` runs a registered task and stores its record, `list` lists stored runs, `show` prints one stored record and `reproduce` runs a stored configuration again and compares the results. These commands read the environment and the registry of the machine, so their output depends on the setup and is not shown here:

```bash
amplituhedron ai budget
amplituhedron ai ask "How many positroid cells does Gr(2,5) have?"
amplituhedron experiment run --task sample_positivity --param n=6 --param k=2 --param count=20 --seed 7
amplituhedron experiment list --limit 5
amplituhedron experiment reproduce <run-id>
```

The command `info` prints the versions, the optional packages, the data directory and the assistant settings, and it names only the variables that are set, never their values. The command `doctor` runs self-checks of the installation, and `features` lists the catalogue features with their status:

```bash
amplituhedron info --json
amplituhedron doctor
amplituhedron features --kind research
```

## Status

The commands on this page are exact computations, except that the form and the membership results carry the statuses printed beside them, and the output of `info` and `doctor` depends on the machine. The API pages for the command line are {doc}`cli <../api/generated/amplituhedron.cli>` and {doc}`manifest <../api/generated/amplituhedron.ai.manifest>`, the second of which lists every command. The related notebook is `notebooks/11_visualization.ipynb`.
