# The dashboard

This tutorial describes the interactive dashboard: its controls, how it pauses and resumes an experiment, how it exports a record and what its projection plots mean. The dashboard is a view onto the same engines that the rest of the laboratory uses, so every number it shows is an exact computation or a labelled numerical result.

## Opening the dashboard

The function `launch` creates a dashboard for given parameters $(k,n,m)$. The defaults are $k=2$, $n=6$ and $m=2$, and the method `dashboard` on the laboratory creates one as well:

```python
>>> from amplituhedron.viz.dashboard import launch
>>> board = launch(k=2, n=6, m=2)

```

The validation checks run when you ask for them with `on_validate`. The first check confirms that the external data has positive maximal minors, and each check reports whether it passed and the status it carries:

```python
>>> checks = board.on_validate()
>>> checks[0]["check"], checks[0]["passed"], checks[0]["status"]
('external data Z has positive maximal minors', True, 'exact')

```

## The controls

The dashboard has seven controls, each of which is a method:

- `on_start` creates a runner for the chosen experiment with the current parameters, and takes its first step at once.
- `on_pause` stops a running experiment between two steps, and the status line states how many steps were done.
- `on_resume` continues a paused experiment until it ends, and it does nothing when no experiment is unfinished.
- `on_export` writes the current record to a file, and it returns the path written.
- `on_compare` compares the stored records that share a configuration, and it reports whether their outputs are identical.
- `on_validate` runs the validation checks shown above.
- `on_report` returns a Markdown report of the current parameters and results, with the projection warning at its head.

With no stored records, the comparison has nothing to compare:

```python
>>> board.on_compare()
{'runs': 0, 'identical': None}

```

The report begins with a title and a warning about projections, and it lists the parameters in order:

```python
>>> print(board.on_report().splitlines()[0])
# Dashboard report
>>> board.registry.close()

```

## Pause and resume

An experiment is a sequence of steps, and the runner advances it one step at a time. `on_pause` stops the runner between two steps and keeps its state, and `on_resume` continues the same run to its end.

## Export

`on_export` chooses its format from the file suffix. A `.json` file, which is the default and is written as `amplituhedron_dashboard.json` in the working directory, holds the parameters, the last run and the last validation. A `.jsonl` file holds every run in the registry, one run per line, and any other suffix exports the current figure.

## What the projections mean

Every plot on the dashboard is a projection of a finite sample. A projection of a high-dimensional object onto two or three coordinates keeps only a shadow of it, so two points that look close in the picture can be far apart in the object. The dashboard states this on its plots and in its reports, because the picture alone cannot decide membership or the value of a form. For those questions use the exact functions of the tree and forms packages, as in the other tutorials.

## Status

The validation checks are exact computations, and the status of each check is printed beside its result. Pausing and resuming do not change any number. The API page for this tutorial is {doc}`dashboard <../api/generated/amplituhedron.viz.dashboard>`. The related notebook is `notebooks/11_visualization.ipynb`.
