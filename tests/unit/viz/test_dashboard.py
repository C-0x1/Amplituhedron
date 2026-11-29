"""The research dashboard, driven headlessly through its handlers."""

from __future__ import annotations

import asyncio

import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure

from amplituhedron.core.configuration import override
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.serialization import load_json
from amplituhedron.experiments.registry import ExperimentRegistry
from amplituhedron.viz.dashboard import BANNER_TEXT, Dashboard, launch


@pytest.fixture
def dash():
    dashboard = Dashboard(k=2, n=6, m=2)
    dashboard.math.count.value = 12
    return dashboard


def test_constructs_headlessly_with_a_projection_banner(dash):
    assert "projection" in BANNER_TEXT and "projection" in dash.banner.value
    assert dash.banner in dash.box.children and dash.output in dash.box.children
    assert repr(dash) == "Dashboard(n=6, k=2, m=2, view='cloud')"
    assert dash.runner is None and len(dash.registry) == 0
    with pytest.raises(ValidationError, match="steps_per_tick"):
        Dashboard(steps_per_tick=0)


def test_refresh_populates_the_output_area():
    dashboard = Dashboard(k=2, n=6, m=2, auto_refresh=False)
    dashboard.math.count.value = 10
    assert dashboard.output.outputs == ()
    with override(static=True):
        figure = dashboard.refresh()
    assert isinstance(figure, Figure)
    (bundle,) = dashboard.output.outputs
    assert bundle["output_type"] == "display_data" and len(bundle["data"]["image/png"]) > 1000
    assert dashboard.status.level == "ok" and "projection" in dashboard.status.message
    with override(static=False):
        figure = dashboard.refresh()
    assert isinstance(figure, go.Figure) and figure.data[0].type == "scatter3d"
    (bundle,) = dashboard.output.outputs
    assert "application/vnd.plotly.v1+json" in bundle["data"] and "text/html" in bundle["data"]


def test_rejected_parameters_keep_the_previous_state(dash):
    before = dash.output.outputs
    dash.math.k.value = 4
    dash.math.m.value = 3  # n = 6 < 4 + 3
    assert dash.math.m.value == 2 and dash.math.valid == {"k": 4, "n": 6, "m": 2}
    assert dash.status.level == "error" and "n >= k + m" in dash.status.message
    assert dash.output.outputs != before  # the accepted change of k was drawn
    assert repr(dash) == "Dashboard(n=6, k=4, m=2, view='cloud')"


def test_every_view_and_option_draws(dash):
    with override(static=True):
        dash.viz.boundary.value = "interior and codimension-1 cells"
        assert len(dash.figure.axes[0].collections) == 2
        assert "need not lie on the boundary" in dash.status.message
        for view in ("matrix", "minors", "cells", "cloud"):
            dash.viz.view.value = view
            assert isinstance(dash.figure, Figure) and dash.status.level == "ok"
            assert view in dash.status.message
        dash.viz.dimensions.value = "2D"
        assert dash.figure.axes[0].name == "rectilinear"
        dash.viz.projection.value = "principal components"
        assert "of the variance" in dash.status.message
        dash.viz.projection.value = "random directions"
        assert "random-orthogonal" in dash.status.message
    with override(static=False):
        dash.refresh()
        assert [trace.type for trace in dash.figure.data] == ["scatter", "scatter"]
        dash.viz.dimensions.value = "3D"
        assert [trace.type for trace in dash.figure.data] == ["scatter3d", "scatter3d"]


def test_low_dimensional_charts_and_the_cell_view_limit():
    dashboard = Dashboard(k=1, n=4, m=1)
    dashboard.math.count.value = 8
    with override(static=True):
        dashboard.refresh()
        assert dashboard.figure.axes[0].name == "rectilinear"  # a one-dimensional chart on a line
        dashboard.math.m.value = 3
        assert "all 3 chart coordinates" in dashboard.status.message
        dashboard.math.n.value = 9
        dashboard.viz.view.value = "cells"
    assert dashboard.status.level == "error" and "limited to n <= 7" in dashboard.status.message


def test_start_pause_resume(dash):
    dash.on_pause()
    assert "nothing to pause" in dash.status.message
    dash.on_resume()
    assert "no unfinished experiment" in dash.status.message
    dash.on_start()
    assert dash.runner.state == "running" and dash.runner.steps == 1
    dash.on_pause()
    assert dash.runner.state == "paused" and "Paused" in dash.status.message
    dash.on_resume()
    assert dash.runner.state == "done"
    record = dash.runner.result
    assert record.outputs["count"] == 12 and record.validation == {"all_totally_positive": True}
    assert dash.registry.get(record.id).outputs == record.outputs
    assert "sample_positivity" in dash.results.value and dash.status.level == "ok"


def test_buttons_call_the_handlers(dash):
    dash.research.task.value = "cell_census"
    dash.research.start.click()
    dash.research.resume.click()
    assert dash.runner.state == "done" and dash.runner.result.outputs["total"] == 473
    dash.research.validate.click()
    assert len(dash.validation) == 4
    dash.research.report.click()
    assert "Dashboard report" in dash.results.value


def test_the_event_loop_drives_a_run_and_leaves_room_for_pause():
    async def scenario():
        dashboard = Dashboard(k=2, n=5, m=2, auto_refresh=False)
        dashboard.math.count.value = 30
        dashboard.tick_seconds = dashboard.tick_budget = 0.0
        dashboard.on_start()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        dashboard.on_pause()
        paused_at = dashboard.runner.steps
        for _ in range(5):
            await asyncio.sleep(0)
        assert dashboard.runner.state == "paused" and dashboard.runner.steps == paused_at
        dashboard.on_resume()
        while dashboard.runner.state == "running":
            await asyncio.sleep(0)
        return paused_at, dashboard.runner.result

    paused_at, record = asyncio.run(scenario())
    assert 0 < paused_at < 30
    assert record.status == "done" and record.outputs["count"] == 30


def test_compare_checks_that_repeated_runs_agree(dash):
    assert dash.on_compare() == {"runs": 0, "identical": None}
    dash.on_start()
    dash.on_resume()
    assert dash.on_compare()["runs"] == 1 and "two finished runs" in dash.status.message
    dash.on_start()
    dash.on_resume()
    verdict = dash.on_compare()
    assert verdict["runs"] == 2 and verdict["identical"] is True
    assert "identical outputs" in dash.results.value


def test_form_independence_and_failed_runs_are_reported():
    dashboard = Dashboard(k=1, n=5, m=2, auto_refresh=False)
    dashboard.math.count.value = 3
    dashboard.research.task.value = "form_independence"
    dashboard.on_start()
    dashboard.on_resume()
    assert dashboard.runner.result.validation == {"independent_of_triangulation": True}
    dashboard.math.m.value = 4  # form_independence needs n >= m + 2
    dashboard.on_start()
    assert dashboard.runner.state == "failed" and dashboard.status.level == "error"


def test_validate_in_both_modes_and_for_m_without_a_sign_flip_test(dash):
    rows = dash.on_validate()
    assert [row["passed"] for row in rows] == [True, True, True, True]
    assert [row["status"] for row in rows] == ["exact", "exact", "exact", "theorem"]
    assert "Validation" in dash.results.value and dash.status.level == "ok"
    dash.math.mode.value = "numeric"
    assert [row["status"] for row in dash.on_validate()][1:3] == ["numeric", "numeric"]
    dash.math.m.value = 4
    assert dash.on_validate()[-1]["status"] == "conjectural"
    dash.math.m.value = 3
    last = dash.on_validate()[-1]
    assert last["passed"] is None and last["status"] == "not available"


def test_export_state_registry_and_figure(dash, tmp_path, monkeypatch):
    with override(static=True):
        dash.refresh()
        dash.on_start()
        dash.on_resume()
        dash.on_validate()
        state = load_json(dash.on_export(tmp_path / "state.json"))
        assert state["parameters"]["n"] == 6 and state["record"]["status"] == "done"
        assert len(state["validation"]) == 4 and "projection" in state["note"]
        runs = dash.on_export(tmp_path / "runs.jsonl")
        with ExperimentRegistry(":memory:") as other:
            assert other.import_jsonl(runs) == 1
        picture = dash.on_export(tmp_path / "cloud.png")
        assert picture.read_bytes()[:4] == b"\x89PNG"
        assert dash.on_export(tmp_path / "cloud.html") is None  # a static figure has no HTML export
        assert dash.status.level == "error"
        monkeypatch.chdir(tmp_path)
        assert dash.on_export().name == "amplituhedron_dashboard.json"


def test_export_of_a_figure_needs_a_figure(tmp_path):
    dashboard = Dashboard(auto_refresh=False)
    assert dashboard.on_export(tmp_path / "none.png") is None
    assert "no figure yet" in dashboard.status.message


def test_report_and_launch():
    with override(static=True):
        dashboard = launch(k=1, n=4, m=2, auto_refresh=False)
    assert len(dashboard.output.outputs) == 1
    report = dashboard.on_report()
    assert report.startswith("# Dashboard report") and BANNER_TEXT in report
    assert "No experiment has been run." in report and "No validation has been run." in report
    dashboard.math.count.value = 4
    dashboard.on_start()
    dashboard.on_resume()
    dashboard.on_validate()
    report = dashboard.on_report()
    assert "status done" in report and "[theorem]" in report
    assert "&gt;" in dashboard.results.value  # the report is escaped inside the HTML panel


def test_cauchy_external_data_is_positive_and_drawn(dash):
    with override(static=True):
        dash.math.data.value = "cauchy"
    assert dash.status.level == "ok"
    rows = dash.on_validate()
    assert rows[0]["passed"] is True and rows[-1]["passed"] is True


def test_starting_again_replaces_the_running_experiment():
    async def scenario():
        dashboard = Dashboard(k=2, n=5, m=2, auto_refresh=False)
        dashboard.math.count.value = 20
        dashboard.tick_seconds = dashboard.tick_budget = 0.0
        dashboard.on_start()
        await asyncio.sleep(0)
        first = dashboard.runner
        dashboard.on_start()
        while dashboard.runner.state == "running":
            await asyncio.sleep(0)
        return first, dashboard.runner

    first, second = asyncio.run(scenario())
    assert first is not second and second.state == "done"
    assert first.state == "running" and first.steps < 20  # abandoned, never finished
