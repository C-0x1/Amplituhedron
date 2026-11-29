r"""A research workflow in four stages: plan experiments, run them, verify the runs and write a report.

:func:`research_workflow` takes a goal in plain words and passes it through four stages:

planner
    :func:`amplituhedron.ai.planner.plan_experiments` asks the model for experiments and keeps only
    the proposals that the laboratory accepts.
executor
    Each accepted configuration is run by :class:`~amplituhedron.experiments.runner.ExperimentRunner`.
verifier
    Each finished run is run again from scratch and the outputs are compared. The self-checks of
    the task are read. Where an independent method exists, the result is cross-validated: the
    f-vector of a cell census is compared with Williams' generating function, and sampled matrices
    are classified again with the minimal set of minors.
reporter
    :func:`amplituhedron.ai.report_writer.narrate_report` writes prose around the tables, and the
    verification table is added to the report.

The model only proposes the plan and writes the prose. Every number in the records and in the
verification table is computed by the laboratory. When the model cannot be reached, or its plan is
not usable, the workflow still returns: the log says which stage failed, and the report is built
from the tables alone. Each stage is logged to the logger ``amplituhedron.ai.workflow`` and to the
``log`` entry of the result.

Examples
--------
>>> import json
>>> from amplituhedron.ai.mock import mock_client
>>> plan = {"proposals": [{"name": "census", "task": "cell_census", "parameters": {"k": 2, "n": 4}}]}
>>> outcome = research_workflow("Count the cells of Gr(2, 4).", client=mock_client([json.dumps(plan)]))
>>> outcome["records"][0].outputs["f_vector"], outcome["verified"]
([6, 12, 10, 4, 1], True)
>>> [entry["stage"] for entry in outcome["log"]][:2]
['planner', 'executor']
"""

from __future__ import annotations

import contextlib
import logging
import math
import warnings
from collections.abc import Callable
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.messages import ProviderError
from amplituhedron.ai.planner import plan_experiments
from amplituhedron.ai.report_writer import narrate_report
from amplituhedron.core.errors import AmplituhedronError, ValidationError
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.reproducibility import compare_records, reproduce
from amplituhedron.experiments.runner import ExperimentRecord, ExperimentRunner
from amplituhedron.grassmannian.minimal_tests import is_totally_positive_fast
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.grassmannian.sampling import sample_positive
from amplituhedron.numerical.crossval import cross_validate, register_method
from amplituhedron.positroids.enumeration import f_vector
from amplituhedron.research.reports import ReportBuilder, report_from_experiments

__all__ = ["MAX_SAMPLES_CHECKED", "WORKFLOW_STAGES", "research_workflow", "williams_f_vector"]
__features__ = ("AI66",)

WORKFLOW_STAGES = ("planner", "executor", "verifier", "reporter")
"""The stages of the workflow, in order."""

MAX_SAMPLES_CHECKED = 50
"""The verifier classifies at most this many sampled matrices of one run a second time."""

_LOGGER = logging.getLogger(__name__)
_NOT_APPLICABLE = "not applicable"
_F_VECTOR_TASK = "positroid_f_vector"
_POSITIVITY_TASK = "total_positivity"


def _poly_mul(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def _poly_pow(a: list[int], exponent: int) -> list[int]:
    out = [1]
    for _ in range(exponent):
        out = _poly_mul(out, a)
    return out


def _q_integer(m: int) -> list[int]:
    return [1] * m if m > 0 else [0]


def williams_f_vector(k: int, n: int) -> list[int]:
    r"""The number of positroid cells of each dimension, from Williams' generating function.

    The cells of the totally nonnegative Grassmannian of ``(k, n)`` are counted by dimension by

    .. math::

        A_{k,n}(q) = q^{-k^2} \sum_{i=0}^{k-1} (-1)^i \binom{n}{i}
            \left( q^{ki} [k-i]^i [k-i+1]^{n-i} - q^{(k+1)i} [k-i-1]^i [k-i]^{n-i} \right),

    where :math:`[j] = 1 + q + \dots + q^{j-1}`. The coefficient of :math:`q^d` is the number of
    cells of dimension ``d``. The formula does not enumerate cells, so it checks an enumeration
    independently.

    Notes
    -----
    Status: theorem.

    References
    ----------
    [Williams2005]

    Examples
    --------
    >>> williams_f_vector(2, 4)
    [6, 12, 10, 4, 1]
    >>> sum(williams_f_vector(3, 6))
    883
    """
    if not 0 < k < n:
        raise ValidationError(f"need 0 < k < n, got k={k}, n={n}")
    total = [0] * (k * n + k + 2)
    for i in range(k):
        first = _poly_mul(_poly_pow(_q_integer(k - i), i), _poly_pow(_q_integer(k - i + 1), n - i))
        second = _poly_mul(_poly_pow(_q_integer(k - i - 1), i), _poly_pow(_q_integer(k - i), n - i))
        sign = (-1) ** i * math.comb(n, i)
        for degree, value in enumerate(first):
            total[k * i + degree] += sign * value
        for degree, value in enumerate(second):
            total[(k + 1) * i + degree] -= sign * value
    if any(total[: k * k]) or any(total[k * k + k * (n - k) + 1 :]):  # pragma: no cover - identity
        raise ValidationError("Williams' generating function is not a polynomial of the expected degree")
    return total[k * k : k * k + k * (n - k) + 1]


def _register_methods() -> None:
    methods: tuple[tuple[str, str, Callable[..., Any]], ...] = (
        (_F_VECTOR_TASK, "enumeration", f_vector),
        (_F_VECTOR_TASK, "williams_generating_function", williams_f_vector),
        (_POSITIVITY_TASK, "all_minors", lambda C: classify(C) is Positivity.TOTALLY_POSITIVE),
        (_POSITIVITY_TASK, "minimal_minors", is_totally_positive_fast),
    )
    for task, name, function in methods:
        # A second import of this module finds the methods already registered.
        with contextlib.suppress(ValidationError):
            register_method(task, name, function)


_register_methods()


def _cross_census(record: ExperimentRecord) -> dict[str, Any]:
    k, n = int(record.outputs["k"]), int(record.outputs["n"])
    report = cross_validate(_F_VECTOR_TASK, k, n)
    values = report.value["values"]
    agree = bool(report.value["agree"]) and all(
        list(value) == list(record.outputs["f_vector"]) for value in values.values()
    )
    return {
        "agree": agree,
        "methods": list(report.value["methods"]),
        "status": report.status.value,
        "detail": f"f-vector of Gr({k}, {n}) by enumeration and by Williams' generating function",
    }


def _cross_sampling(record: ExperimentRecord) -> dict[str, Any]:
    outputs = record.outputs
    k, n, method = int(outputs["k"]), int(outputs["n"]), str(outputs["method"])
    seeds = [int(seed) for seed in outputs["sample_seeds"]]
    checked = seeds[:MAX_SAMPLES_CHECKED]
    agree, positive, names, statuses = True, 0, [], set()
    for seed in checked:
        report = cross_validate(_POSITIVITY_TASK, sample_positive(k, n, method, seed).matrix)
        agree = agree and bool(report.value["agree"])
        positive += 1 if report.value["values"].get("all_minors") else 0
        names = list(report.value["methods"])
        statuses.add(report.status.value)
    if len(checked) == len(seeds):
        agree = agree and positive == int(outputs["counts"][Positivity.TOTALLY_POSITIVE.value])
    return {
        "agree": agree,
        "methods": names,
        "status": "exact" if statuses == {"exact"} else "numeric",
        "detail": f"{len(checked)} of {len(seeds)} sampled matrices classified again by two tests",
    }


_CROSS_CHECKS: dict[str, Callable[[ExperimentRecord], dict[str, Any]]] = {
    "cell_census": _cross_census,
    "sample_positivity": _cross_sampling,
}


def _verify(record: ExperimentRecord) -> dict[str, Any]:
    """One row of the verification table for one record."""
    config = record.config
    row: dict[str, Any] = {
        "id": record.id,
        "name": config.name,
        "task": config.task,
        "run_status": record.status,
        "reproduced": None,
        "self_checks": None,
        "cross_validation": _NOT_APPLICABLE,
        "methods": [],
        "status": str(record.outputs.get("status", "numeric")),
        "detail": "",
        "verified": False,
    }
    if record.status != "done":
        row["detail"] = str(record.outputs.get("error", "the run did not finish"))
        return row
    row["reproduced"] = bool(compare_records(record, reproduce(record))["outputs_equal"])
    if record.validation:
        row["self_checks"] = all(bool(value) for value in record.validation.values())
    check = _CROSS_CHECKS.get(config.task)
    if check is not None:
        try:
            outcome = check(record)
        except (AmplituhedronError, KeyError, TypeError, ValueError) as exc:
            row["cross_validation"] = "disagree"
            row["detail"] = f"the cross-validation could not be made: {type(exc).__name__}: {exc}"
        else:
            row["cross_validation"] = "agree" if outcome["agree"] else "disagree"
            row["methods"] = outcome["methods"]
            row["detail"] = outcome["detail"]
            if outcome["agree"]:
                row["status"] = outcome["status"]
    row["verified"] = bool(
        row["reproduced"] and row["self_checks"] is not False and row["cross_validation"] != "disagree"
    )
    return row


def _word(value: bool | None) -> str:
    return _NOT_APPLICABLE if value is None else ("yes" if value else "no")


def _verification_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    table = [
        [
            "Run",
            "Task",
            "Finished",
            "Reproduced",
            "Self-checks",
            "Cross-validation",
            "Claimed status",
            "Verified",
        ]
    ]
    for row in rows:
        table.append(
            [
                row["name"],
                row["task"],
                _word(row["run_status"] == "done"),
                _word(row["reproduced"]),
                _word(row["self_checks"]),
                row["cross_validation"],
                row["status"],
                _word(row["verified"]),
            ]
        )
    return table


def research_workflow(
    goal: str, client: SupportsComplete | None = None, max_experiments: int = 3
) -> dict[str, Any]:
    """Plan experiments for a goal, run them, verify the runs and write a report.

    Parameters
    ----------
    goal
        The question the experiments should help answer, in plain words.
    client
        The chat client; ``None`` uses the configured client. With a scripted mock client the whole
        workflow runs offline.
    max_experiments
        The largest number of experiments that are run.

    Returns
    -------
    dict
        ``goal``; ``plan`` (the accepted configurations); ``records`` (one
        :class:`~amplituhedron.experiments.runner.ExperimentRecord` per configuration);
        ``verification`` (one row per record with ``reproduced``, ``self_checks``,
        ``cross_validation``, ``methods``, ``status``, ``detail`` and ``verified``); ``report`` (a
        :class:`~amplituhedron.research.reports.ReportBuilder`); ``narrated`` (whether the model
        wrote the prose of the report); ``verified`` (true when at least one run exists and every
        run is verified); and ``log`` (one entry per stage event, with ``stage`` and ``message``).

    Raises
    ------
    ValidationError
        If the goal is empty or ``max_experiments`` is below 1.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValidationError("research_workflow needs a goal in words")
    if max_experiments < 1:
        raise ValidationError("max_experiments must be at least 1")
    goal = goal.strip()
    log: list[dict[str, str]] = []

    def note(stage: str, message: str) -> None:
        log.append({"stage": stage, "message": message})
        _LOGGER.info("%s: %s", stage, message)

    plan: list[ExperimentConfig] = []
    try:
        with warnings.catch_warnings(record=True) as dropped:
            warnings.simplefilter("always")
            plan = plan_experiments(goal, client=client, count=max_experiments)
        for warning in dropped:
            note("planner", str(warning.message))
        note("planner", f"{len(plan)} experiment(s) accepted: {', '.join(c.name for c in plan) or 'none'}")
    except (ProviderError, AmplituhedronError) as exc:
        note("planner", f"no plan: {type(exc).__name__}: {exc}")

    records: list[ExperimentRecord] = []
    for config in plan:
        record = ExperimentRunner(config).run()
        records.append(record)
        note("executor", f"{config.name} ({config.task}) ended as {record.status} in {record.duration:.3f} s")

    rows = [_verify(record) for record in records]
    for row in rows:
        verdict = "verified" if row["verified"] else "NOT verified"
        note("verifier", f"{row['name']}: {verdict}; cross-validation {row['cross_validation']}")

    narrated = False
    if not records:
        report = ReportBuilder("Experiment report")
        report.add_section("Experiments", "No experiment was run, because no plan was accepted.")
    else:
        try:
            report = narrate_report(records, client)
            narrated = True
        except (ProviderError, AmplituhedronError) as exc:
            report = report_from_experiments(records, "Experiment report")
            note("reporter", f"no prose: {type(exc).__name__}: {exc}")
    report.add_section(
        "Verification",
        "Each finished run was run again from scratch and its outputs were compared. The self-checks of"
        " the task were read. Where an independent method exists, the result was computed a second"
        " time by that method. Agreement of finitely many checks is evidence, not proof.",
    )
    if rows:
        report.add_table(_verification_table(rows))
        details = [f"- {row['name']}: {row['detail']}" for row in rows if row["detail"]]
        if details:
            report.add_section("Verification details", "\n".join(details))
    report.add_section("Workflow", "\n".join([f"Goal: {goal}", "", *(_log_line(e) for e in log)]))
    note("reporter", "report written with model prose" if narrated else "report written from the tables")
    return {
        "goal": goal,
        "plan": plan,
        "records": records,
        "verification": rows,
        "report": report,
        "narrated": narrated,
        "verified": bool(rows) and all(row["verified"] for row in rows),
        "log": log,
    }


def _log_line(entry: dict[str, str]) -> str:
    return f"- {entry['stage']}: {entry['message']}"
