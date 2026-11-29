"""The interactive research dashboard: parameters, pictures, experiments, validation and reports.

The dashboard draws samples of an amplituhedron in a chart, runs registered experiments in small
steps (so that Pause works), validates the samples and writes reports.  A permanent banner says what
every picture is: a projection or a finite sample, never the whole high-dimensional object.

Inside a notebook the experiment is driven by the running event loop, one batch of steps per tick,
which leaves room for the Pause button.  Without an event loop (in a plain script) Start performs the
first batch only and Resume carries the run to its end.
"""

from __future__ import annotations

import asyncio
import html
import time
from pathlib import Path
from typing import Any

import ipywidgets as widgets

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import AmplituhedronError, ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.serialization import save_json
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.experiments.runner import ExperimentRunner
from amplituhedron.positroids.enumeration import f_vector
from amplituhedron.viz import _dashboard_support as support
from amplituhedron.viz.controls import math_controls, read_params, research_controls, status_bar, viz_controls
from amplituhedron.viz.export import export_figure
from amplituhedron.viz.matrices import plot_matrix, plot_minors_bar
from amplituhedron.viz.palette import FOAM, INK
from amplituhedron.viz.posets import plot_f_vector

__all__ = ["BANNER_TEXT", "Dashboard", "launch"]
__features__ = ("C2",)

BANNER_TEXT = (
    "Every plot here is a projection or a finite sample. It shows a shadow of a high-dimensional "
    "object and does not contain all information about it."
)
MAX_CELL_VIEW_N = 7


class Dashboard:
    """Controls, a picture, an experiment runner and a results panel in one widget.

    Parameters
    ----------
    k, n, m
        Initial parameters (``n >= k + m``).
    registry
        Where finished runs are kept; an in-memory registry by default.
    steps_per_tick
        Least number of experiment steps between two opportunities to pause.  Inside an event loop
        a tick goes on for ``tick_budget`` seconds (0.03 by default) and then yields for
        ``tick_seconds``.
    auto_refresh
        Redraw whenever a control changes.

    Examples
    --------
    >>> dash = Dashboard(k=1, n=5, m=2, auto_refresh=False)
    >>> dash.math.count.value = 12
    >>> _ = dash.refresh()
    >>> len(dash.output.outputs), "projection" in dash.banner.value
    (1, True)
    """

    def __init__(
        self,
        k: int = 2,
        n: int = 6,
        m: int = 2,
        registry: ExperimentRegistry | None = None,
        steps_per_tick: int = 1,
        auto_refresh: bool = True,
    ) -> None:
        if steps_per_tick < 1:
            raise ValidationError(f"need steps_per_tick >= 1, got {steps_per_tick}")
        self.status = status_bar()
        self.math = math_controls(self.status, k=k, n=n, m=m)
        self.viz = viz_controls()
        self.research = research_controls()
        self.banner = widgets.HTML(
            f'<div style="background:{FOAM};color:{INK};border-left:4px solid {INK};padding:6px 10px">'
            f"<b>Read this first.</b> {BANNER_TEXT}</div>"
        )
        self.output = widgets.Output()
        self.results = widgets.HTML()
        self.registry = registry if registry is not None else ExperimentRegistry(":memory:")
        self.steps_per_tick = steps_per_tick
        self.tick_seconds = 0.01
        self.tick_budget = 0.03
        self.runner: ExperimentRunner | None = None
        self.figure: Any = None
        self.samples: dict[str, Any] | None = None
        self._sample_key: tuple[Any, ...] | None = None
        self.validation: list[dict[str, Any]] = []
        self._driver: asyncio.Task[None] | None = None
        self.box = widgets.VBox(
            [
                self.banner,
                widgets.HBox([self.math.box, self.viz.box, self.research.box]),
                self.status.box,
                self.output,
                self.results,
            ]
        )
        handlers = {
            "start": self.on_start,
            "pause": self.on_pause,
            "resume": self.on_resume,
            "export": self.on_export,
            "compare": self.on_compare,
            "validate": self.on_validate,
            "report": self.on_report,
        }
        for name, button in self.research.buttons().items():
            button.on_click(lambda _button, handler=handlers[name]: handler())
        if auto_refresh:
            self.math.on_change(self._redraw)
            for widget in (self.viz.view, self.viz.projection, self.viz.dimensions, self.viz.boundary):
                widget.observe(lambda _change: self._redraw(), names="value")

    def __repr__(self) -> str:
        p = read_params(self.math)
        return f"Dashboard(n={p['n']}, k={p['k']}, m={p['m']}, view={self.viz.view.value!r})"

    def _params(self) -> tuple[dict[str, Any], AmplituhedronParams, Any]:
        p = read_params(self.math)
        params = AmplituhedronParams(p["n"], p["k"], p["m"])
        return p, params, support.external_data(params, p["data"], p["seed"])

    @staticmethod
    def _key(p: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(p[name] for name in ("n", "k", "m", "count", "seed", "data"))

    def _redraw(self) -> None:
        self.refresh()

    def refresh(self) -> Any:
        """Recompute the samples and redraw the current view; return the figure (``None`` on error).

        The cloud view is a plotly figure unless the configuration asks for static output; the
        matrix, minor and cell views are always static.
        """
        try:
            p, params, Z = self._params()
            view = self.viz.view.value
            note = ""
            if view == "cells":
                if params.n > MAX_CELL_VIEW_N:
                    raise ValidationError(f"the cell view is limited to n <= {MAX_CELL_VIEW_N}")
                figure: Any = plot_f_vector(f_vector(params.k, params.n))
            else:
                dims = 3 if self.viz.dimensions.value == "3D" else 2
                with_cells = self.viz.boundary.value != "interior only"
                cloud = support.build_cloud(
                    params, Z, p["count"], p["seed"], self.viz.projection.value, dims, with_cells
                )
                self.samples, self._sample_key = cloud["samples"], self._key(p)
                first = self.samples["exact_C"][0]
                if view == "matrix":
                    figure = plot_matrix(
                        first, title=f"First sampled matrix C (seed {self.samples['seeds'][0]})"
                    )
                elif view == "minors":
                    figure = plot_minors_bar(first)
                else:
                    figure = (
                        support.cloud_static(cloud)
                        if get_config().static
                        else support.cloud_interactive(cloud)
                    )
                    note = f" {cloud['label']}." + (f" {support.CELL_NOTE}" if with_cells else "")
        except AmplituhedronError as exc:
            self.status.set(f"Could not draw: {exc}", "error")
            return None
        self.figure = figure
        self.output.outputs = (support.display_bundle(figure),)
        self.status.set(f"Showing the {view} view for n = {p['n']}, k = {p['k']}, m = {p['m']}.{note}", "ok")
        return figure

    def _tick(self, budget: float = 0.0) -> None:
        runner = self.runner
        if runner is None:
            return
        clock, steps = time.perf_counter(), 0
        while runner.state in ("idle", "running"):
            if steps >= self.steps_per_tick and time.perf_counter() - clock >= budget:
                break
            runner.step()
            steps += 1
        if runner.state == "running":
            done, total = runner.progress.get("done", runner.steps), runner.progress.get("total", "?")
            self.status.set(f"Running {runner.config.task}: {done} of {total}.")
        elif runner.state in ("done", "failed"):
            self._show_record()

    async def _drive_async(self) -> None:
        try:
            while self.runner is not None and self.runner.state in ("idle", "running"):
                self._tick(self.tick_budget)
                await asyncio.sleep(self.tick_seconds)
        except Exception as exc:
            self.status.set(f"The experiment driver stopped: {type(exc).__name__}: {exc}", "error")

    def _drive(self, finish: bool) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            if self._driver is not None and not self._driver.done():
                self._driver.cancel()
            self._driver = loop.create_task(self._drive_async())
        elif finish:
            while self.runner is not None and self.runner.state in ("idle", "running"):
                self._tick()

    def _show_record(self) -> None:
        if self.runner is None:
            return
        record = self.runner.result
        rows = [{"quantity": key, "value": value} for key, value in record.outputs.items()]
        rows += [{"quantity": f"check: {key}", "value": value} for key, value in record.validation.items()]
        title = (
            f"<b>{record.config.task}</b>: {record.status} in {record.duration:.3f} s (run {record.id[:8]})"
        )
        self.results.value = title + support.html_table(rows, ("quantity", "value"))
        level = "ok" if record.status == "done" else "error"
        self.status.set(f"Experiment {record.config.task} {record.status}.", level)

    def on_start(self) -> None:
        """Start the chosen experiment with the current parameters."""
        try:
            config = support.experiment_config(str(self.research.task.value), read_params(self.math))
            self.runner = ExperimentRunner(config, self.registry)
        except AmplituhedronError as exc:
            self.status.set(f"Could not start: {exc}", "error")
            return
        self._tick()
        self._drive(finish=False)

    def on_pause(self) -> None:
        """Pause the running experiment between two steps."""
        if self.runner is None or self.runner.state != "running":
            self.status.set("Nothing is running, so there is nothing to pause.")
            return
        self.runner.pause()
        self.status.set(f"Paused {self.runner.config.task} after {self.runner.steps} steps.")

    def on_resume(self) -> None:
        """Continue a paused (or waiting) experiment to its end."""
        if self.runner is None or self.runner.state not in ("paused", "running"):
            self.status.set("There is no unfinished experiment to resume.")
            return
        if self.runner.state == "paused":
            self.runner.resume(finish=False)
        self._drive(finish=True)

    def on_export(self, path: str | Path | None = None) -> Path | None:
        """Write the dashboard state, the registry or the current figure, chosen by the suffix.

        ``.json`` (the default, ``amplituhedron_dashboard.json`` in the working directory) holds the
        parameters, the last run and the last validation; ``.jsonl`` holds every registered run; any
        other suffix exports the current figure.
        """
        target = Path(path) if path is not None else Path.cwd() / "amplituhedron_dashboard.json"
        try:
            if target.suffix == ".jsonl":
                self.registry.export_jsonl(target)
            elif target.suffix == ".json":
                state = {
                    "parameters": read_params(self.math),
                    "view": {
                        name: getattr(self.viz, name).value
                        for name in ("view", "projection", "dimensions", "boundary")
                    },
                    "record": self.runner.result.to_dict() if self.runner is not None else None,
                    "validation": self.validation,
                    "note": BANNER_TEXT,
                }
                target.parent.mkdir(parents=True, exist_ok=True)
                save_json(state, target)
            else:
                if self.figure is None:
                    raise ValidationError("there is no figure yet; refresh the dashboard first")
                export_figure(self.figure, target)
        except (AmplituhedronError, OSError) as exc:
            self.status.set(f"Could not export: {exc}", "error")
            return None
        self.status.set(f"Exported to {target}.", "ok")
        return target

    def on_compare(self) -> dict[str, Any]:
        """Compare the outputs of the finished runs that share the last run's configuration hash."""
        if self.runner is None:
            self.status.set("Run an experiment first; Compare checks that repeated runs agree.")
            return {"runs": 0, "identical": None}
        digest = self.runner.config.config_hash()
        runs = [r for r in self.registry.find(config_hash=digest) if r.status == "done"]
        if len(runs) < 2:
            self.status.set("Compare needs two finished runs of the same configuration; press Start again.")
            return {"runs": len(runs), "identical": None, "config_hash": digest}
        identical = all(run.outputs == runs[0].outputs for run in runs[1:])
        rows = [{"run": r.id[:8], "started": r.started, "seconds": f"{r.duration:.3f}"} for r in runs]
        verdict = "identical outputs" if identical else "DIFFERENT outputs"
        self.results.value = f"<b>{len(runs)} runs, {verdict}</b>" + support.html_table(
            rows, ("run", "started", "seconds")
        )
        self.status.set(f"Compared {len(runs)} runs: {verdict}.", "ok" if identical else "error")
        return {"runs": len(runs), "identical": identical, "config_hash": digest}

    def on_validate(self) -> list[dict[str, Any]]:
        """Run the positivity and membership checks on the current samples and show a status table."""
        try:
            p, params, Z = self._params()
            if self.samples is None or self._sample_key != self._key(p):
                cloud = support.build_cloud(params, Z, p["count"], p["seed"], "coordinates", 2, False)
                self.samples, self._sample_key = cloud["samples"], self._key(p)
            self.validation = support.validation_rows(params, Z, self.samples, p["mode"])
        except AmplituhedronError as exc:
            self.status.set(f"Could not validate: {exc}", "error")
            return []
        self.results.value = "<b>Validation</b>" + support.html_table(
            self.validation, ("check", "passed", "status", "detail")
        )
        failed = [row["check"] for row in self.validation if row["passed"] is False]
        if failed:
            self.status.set(f"Validation failed: {'; '.join(failed)}.", "error")
        else:
            self.status.set("Validation passed (see the status of each check).", "ok")
        return self.validation

    def on_report(self) -> str:
        """Markdown report of the parameters, the last run and the last validation."""
        record = self.runner.result if self.runner is not None else None
        report = support.report_text(BANNER_TEXT, read_params(self.math), record, self.validation)
        self.results.value = f"<pre>{html.escape(report)}</pre>"
        self.status.set("Report written below.", "ok")
        return report

    def show(self) -> None:
        """Draw the current view and, inside IPython, display the dashboard."""
        self.refresh()
        try:
            from IPython import get_ipython
            from IPython.display import display
        except ImportError:  # pragma: no cover - IPython comes with ipywidgets
            return
        if get_ipython() is not None:
            display(self.box)


def launch(k: int = 2, n: int = 6, m: int = 2, **options: Any) -> Dashboard:
    """Create a dashboard, show it and return it.

    Examples
    --------
    >>> dash = launch(k=1, n=4, m=2, auto_refresh=False)
    >>> dash
    Dashboard(n=4, k=1, m=2, view='cloud')
    """
    dashboard = Dashboard(k=k, n=n, m=m, **options)
    dashboard.show()
    return dashboard
