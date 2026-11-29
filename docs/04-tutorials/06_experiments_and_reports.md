# Experiments and reports

This tutorial configures an experiment, runs it, stores its record in a registry, reproduces it and assembles the records into a report. A record is a finished run together with the configuration, the seed, the outputs, the validation and the environment, so that anyone can run it again and compare the two results.

## Configuring an experiment

An experiment is described by an `ExperimentConfig`. It names a registered task, the parameters of that task, the random seed and the working precision in digits. The configuration also has a hash, which identifies the configuration and not the run:

```python
>>> from amplituhedron.experiments.config import ExperimentConfig, available_tasks
>>> available_tasks()
['cell_census', 'form_independence', 'sample_positivity']
>>> cfg = ExperimentConfig(name="demo", task="sample_positivity",
...                        parameters={"n": 6, "k": 2, "count": 5}, seed=7)
>>> cfg.seed, cfg.precision_digits
(7, 50)

```

Each registered task is a function that reads its parameters, performs a fixed number of steps and returns its outputs. The three tasks above are the ones the laboratory ships.

## Running and registering

The runner executes the task step by step and produces an `ExperimentRecord`. A registry stores records, and the in-memory registry used here keeps them only for the life of the process:

```python
>>> from amplituhedron.experiments.runner import ExperimentRunner
>>> from amplituhedron.experiments.registry import ExperimentRegistry
>>> registry = ExperimentRegistry(":memory:")
>>> record = ExperimentRunner(cfg, registry=registry).run()
>>> record.status
'done'
>>> record.outputs["counts"]
{'totally-positive': 5, 'totally-nonnegative': 0, 'not-positive': 0}
>>> record.id in registry, len(registry)
(True, 1)
>>> registry.close()

```

The output counts show that all five sampled matrices are totally positive. The outputs carry the label `exact`, because every minor is an exact rational number.

## Reproducing a run

A record can be run again from its stored configuration. The comparison reports whether the configurations agree, whether the outputs agree, and which environment fields differ. Because the seed is stored, the second run draws the same samples:

```python
>>> from amplituhedron.experiments.reproducibility import reproduce, compare_records, verify_reproducible
>>> again = reproduce(record)
>>> comparison = compare_records(record, again)
>>> comparison["same_configuration"], comparison["outputs_equal"]
(True, True)
>>> verify_reproducible(cfg, times=2)
True

```

The function `verify_reproducible` runs the configuration the given number of times and checks that every run gives the same outputs.

## Reports

A report collects records, figures, tables and definitions into one document. The method `report` on the laboratory creates the builder, and `render_markdown` turns it into text:

```python
>>> from amplituhedron.sdk.lab import Lab
>>> report = Lab(seed=1).report([record], title="Demo")
>>> report.add_section("Results")
>>> print(report.render_markdown().splitlines()[0])
# Demo

```

The registry timeline below shows eleven experiments of three kinds recorded one after the other:

![Eleven labelled rows, each with one short horizontal bar placed along a time axis, in three colours](../_static/figures/registry_timeline.png)

Eleven experiments of three kinds run one after the other and stored in a registry, drawn as bars on a time axis, each keeping its configuration, seed, outputs, environment and duration.

A parameter sweep stores one record for each point of a grid. The heat map shows the number of cells for a grid of ranks and columns, from a sweep of stored experiments:

![A grid of three rows and five columns of tiles, darker towards the lower right, with a number in each](../_static/figures/sweep_heatmap.png)

The number of positroid cells of $\mathrm{Gr}_{\ge 0}(k,n)$ for $k$ from 1 to 3 and $n$ from 4 to 8, from a sweep of fifteen stored experiments, with the exact count written in each tile.

## Status

The counts, the stored records and the comparison of outputs are exact computations. The durations in the registry timeline are measurements of one machine and carry no mathematical status. The API pages for this tutorial are {doc}`runner <../api/generated/amplituhedron.experiments.runner>`, {doc}`registry <../api/generated/amplituhedron.experiments.registry>` and {doc}`reproducibility <../api/generated/amplituhedron.experiments.reproducibility>`. The related notebook is `notebooks/12_research_analysis.ipynb`.
