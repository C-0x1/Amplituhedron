"""Reproducible experiments: configuration, runner, registry, sweeps and benchmarks."""

from amplituhedron._autoload import attach

__getattr__, __dir__ = attach(__name__)
