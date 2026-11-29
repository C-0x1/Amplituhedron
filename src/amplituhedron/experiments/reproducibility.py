"""Reproducibility: the environment of a run, reruns from stored records and comparisons of records."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from amplituhedron import __version__
from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import dumps, to_jsonable
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.runner import ExperimentRecord, ExperimentRunner

__all__ = ["capture_environment", "compare_records", "reproduce", "verify_reproducible"]
__features__ = ("R50",)

PACKAGES = ("numpy", "scipy", "sympy", "mpmath", "networkx", "matplotlib", "plotly")


def _package_version(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_revision() -> str | None:
    """The commit of the source tree the package was imported from, or ``None``."""
    here = Path(__file__).resolve().parent
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = done.stdout.strip()
    return revision if done.returncode == 0 and revision else None


def capture_environment(precision_digits: int | None = None, seed: int | None = None) -> dict[str, Any]:
    """Interpreter, platform, package versions, source revision, precision and seed of this process.

    Parameters
    ----------
    precision_digits
        Working precision to record; the configured default when omitted.
    seed
        Seed to record; the configured default when omitted.

    Examples
    --------
    >>> env = capture_environment(precision_digits=40, seed=7)
    >>> env["precision_digits"], env["seed"], sorted(env["packages"])[0]
    (40, 7, 'matplotlib')
    """
    config = get_config()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "amplituhedron": __version__,
        "packages": {name: _package_version(name) for name in PACKAGES},
        "git_revision": _git_revision(),
        "precision_digits": config.precision_digits if precision_digits is None else precision_digits,
        "seed": config.seed if seed is None else seed,
    }


def reproduce(record: ExperimentRecord) -> ExperimentRecord:
    """Run the stored configuration of ``record`` again, from scratch, and return the new record.

    Examples
    --------
    >>> from amplituhedron.experiments.runner import ExperimentRunner
    >>> original = ExperimentRunner(ExperimentConfig("c", "cell_census", {"k": 1, "n": 3})).run()
    >>> reproduce(original).outputs == original.outputs
    True
    """
    return ExperimentRunner(ExperimentConfig.from_dict(record.config.to_dict())).run()


def _canonical(value: Any) -> str:
    return dumps(to_jsonable(value), indent=None)


def compare_records(a: ExperimentRecord, b: ExperimentRecord) -> dict[str, Any]:
    """Compare two records: configuration, outputs, validation, and environment differences.

    Outputs are compared through their canonical serialisation, so exact numbers, arrays and
    tuples compare by value and not by identity.

    Examples
    --------
    >>> from amplituhedron.experiments.runner import ExperimentRunner
    >>> first = ExperimentRunner(ExperimentConfig("c", "cell_census", {"k": 1, "n": 3})).run()
    >>> second = reproduce(first)
    >>> compare_records(first, second)["outputs_equal"]
    True
    """
    keys = sorted(set(a.outputs) | set(b.outputs))
    differing = [key for key in keys if _canonical(a.outputs.get(key)) != _canonical(b.outputs.get(key))]
    env_a, env_b = a.environment, b.environment
    env_keys = sorted(set(env_a) | set(env_b))
    environment = [key for key in env_keys if _canonical(env_a.get(key)) != _canonical(env_b.get(key))]
    return {
        "same_configuration": a.config.config_hash() == b.config.config_hash(),
        "outputs_equal": not differing,
        "differing_outputs": differing,
        "validation_equal": _canonical(a.validation) == _canonical(b.validation),
        "environment_differences": environment,
        "status": (a.status, b.status),
    }


def verify_reproducible(config: ExperimentConfig, times: int = 2) -> bool:
    """Run ``config`` ``times`` times from scratch and report whether every run gives the same outputs.

    Raises
    ------
    ValidationError
        If fewer than two runs are requested or a run does not finish.

    Examples
    --------
    >>> verify_reproducible(ExperimentConfig("c", "cell_census", {"k": 2, "n": 4}))
    True
    """
    if times < 2:
        raise ValidationError(f"reproducibility needs at least two runs, got {times}")
    records = [ExperimentRunner(config.validate()).run() for _ in range(times)]
    if any(record.status != "done" for record in records):
        raise ValidationError("a run did not finish, so reproducibility cannot be verified")
    reference = _canonical(records[0].outputs)
    return all(_canonical(record.outputs) == reference for record in records[1:])
