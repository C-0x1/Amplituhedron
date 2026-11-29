# Reproducibility

A result of the laboratory can be run again and compared with its first run. Four things make this possible: random sampling draws from a seed that is part of the configuration, the environment of a run is recorded, each run is stored in a registry with its configuration, and a set of runs can be packed into a bundle whose members are checked by SHA-256 digests. This page describes each of them with examples that have fixed values.

## Seeds

Random sampling draws from the seed in the configuration. The default seed of an experiment is $12345$, so a run with the same configuration draws the same samples in the same order. The continuous-integration workflow also fixes the hash seed of Python to zero, so that the iteration order of hashed collections does not change between runs:

```python
>>> from amplituhedron.experiments.config import ExperimentConfig
>>> ExperimentConfig(name="check", task="sample_positivity").seed
12345

```

## The environment

Each run can record the environment in which it happened. The function `capture_environment` returns the seed, the working precision, the versions of the installed packages, the source revision when one is available, and the platform and Python version. Keeping this information with the record makes a difference in the environment visible when two runs disagree:

```python
>>> from amplituhedron.experiments.reproducibility import capture_environment
>>> environment = capture_environment(seed=7)
>>> environment["seed"], "python" in environment and "platform" in environment
(7, True)

```

## The registry

A run is stored in an experiment registry, together with its configuration, outputs, validation and environment. The registry is a database, and it can be opened in memory for a short session or in a file for a longer one. A stored record is fetched by its identifier, searched for, or taken as one of the latest records, and the registry can export its records as lines of text. The example stores one run in memory and closes the registry when it is finished:

```python
>>> from amplituhedron.experiments.registry import ExperimentRegistry
>>> from amplituhedron.experiments.runner import ExperimentRunner
>>> from amplituhedron.experiments.config import ExperimentConfig
>>> registry = ExperimentRegistry(":memory:")
>>> config = ExperimentConfig(name="demo", task="sample_positivity", parameters={"n": 6, "k": 2, "count": 4}, seed=7)
>>> record = ExperimentRunner(config, registry=registry).run()
>>> record.outputs["counts"]["totally-positive"]
4
>>> registry.close()

```

Conjectures in the research notebook keep a similar trail, and the figure shows the states a conjecture can move through.

![A conjecture lifecycle with four labelled states joined by arrows](../_static/figures/conjecture_lifecycle.png)

The four states of a conjecture in the conjecture notebook and the moves between them: open, supported by a test, refuted by a counterexample, or proved elsewhere with a reference.

The figure also records two refusals made by the notebook: a refuted conjecture cannot be marked as proved, and no conjecture receives the status theorem from a test.

## Bundles

A research bundle packs records, notebooks, datasets and figures into one archive. The archive carries a manifest that lists every other member with its size and SHA-256 digest, and the function `verify_bundle` recomputes the digests, so a changed member is reported. A reader who receives a bundle can therefore check it before using it:

```python
>>> import tempfile
>>> from pathlib import Path
>>> from amplituhedron.interop.bundle import create_bundle, verify_bundle
>>> bundle = create_bundle(Path(tempfile.mkdtemp()) / "run.zip", extra={"purpose": "reproducibility"})
>>> verify_bundle(bundle)["ok"]
True

```

## Status

The seeds, the recorded environment, the registry and the digests are exact software facts, and the examples above compare exact values. Reproducibility is a property of the software, and it does not establish any mathematical statement. The API pages for this page are {doc}`reproducibility <../api/generated/amplituhedron.experiments.reproducibility>`, {doc}`registry <../api/generated/amplituhedron.experiments.registry>` and {doc}`bundle <../api/generated/amplituhedron.interop.bundle>`. The related notebook is `notebooks/12_research_analysis.ipynb`.
