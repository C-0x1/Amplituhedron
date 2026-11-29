"""Private helpers of the research dashboard: data, projected clouds, display bundles and checks."""

from __future__ import annotations

import base64
import html
import io
import json
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure

from amplituhedron.core.exact_linalg import rank
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.runner import ExperimentRecord
from amplituhedron.grassmannian.positivity import Positivity, classify
from amplituhedron.hpc.batched import is_positive_batch
from amplituhedron.positroids.boundaries import boundary_cells
from amplituhedron.tree.external_data import is_positive_data, random_positive_data, standard_data
from amplituhedron.tree.membership import in_interior, membership_report
from amplituhedron.tree.point_cloud import boundary_samples, sample_images
from amplituhedron.tree.projections import (
    apply,
    coordinate_projection,
    pca_projection,
    random_orthogonal_projection,
)
from amplituhedron.viz.geometry2d import plot_point_cloud_2d
from amplituhedron.viz.geometry3d import plot_point_cloud_3d
from amplituhedron.viz.interactive3d import cloud_figure, with_disclaimer
from amplituhedron.viz.palette import CATEGORICAL_LIGHT, HAIRLINE, INK, PAPER, plotly_template

__all__: list[str] = []

INTERIOR_LABEL = "images of sampled positive matrices"
CELL_LABEL = "images of codimension-1 positroid cells"
CELL_NOTE = "Images of codimension-1 positroid cells need not lie on the boundary of the amplituhedron."
VALIDATION_SAMPLES = 50
SAMPLING_METHOD = "bridge"  # the law of the cell charts, so interior and cell clouds are comparable
MAX_FORM_POINTS = 25


def external_data(params: AmplituhedronParams, kind: str, seed: int) -> Any:
    """Positive external data: the moment curve, or a reproducible random Cauchy-type matrix."""
    if kind == "moment":
        return standard_data(params)
    return random_positive_data(params.n, params.ambient_dim, seed, "cauchy")


def build_cloud(
    params: AmplituhedronParams, Z: Any, count: int, seed: int, kind: str, dims: int, with_cells: bool
) -> dict[str, Any]:
    """Sample images, project them to ``dims`` dimensions and describe the projection in words."""
    samples = sample_images(params, Z, count, seed, SAMPLING_METHOD)
    coords = samples["coords"]
    source = coords.shape[1]
    target = min(dims, source)
    if kind == "principal components":
        projection = pca_projection(coords, target)
    elif kind == "random directions":
        projection = random_orthogonal_projection(source, target, seed)
    else:
        projection = coordinate_projection(source, range(target))
    where = f"A(n={params.n}, k={params.k}, m={params.m})"
    if source == target and projection.kind == "coordinate":
        label = f"all {source} chart coordinates of sampled points of {where}"
    else:
        label = f"{projection.kind} projection of the {source}-dimensional chart of {where} to {target}D"
    if projection.explained_variance is not None:
        share = projection.explained_variance
        label += ", more than 99.9%" if 0.999 <= share < 1.0 else f", {share:.1%}"
        label += " of the variance"
    cells = None
    if with_cells:
        top = tuple(i + params.k for i in range(1, params.n + 1))
        faces = boundary_cells(top)
        per_face = max(1, count // (2 * max(len(faces), 1)))
        parts = [boundary_samples(face, Z, per_face, seed)["coords"] for face in faces]
        cells = _pad(apply(projection, np.vstack(parts))) if parts else None
    return {"samples": samples, "interior": _pad(apply(projection, coords)), "cells": cells, "label": label}


def _pad(points: np.ndarray) -> np.ndarray:
    """A one-dimensional chart is drawn on a horizontal line."""
    return np.hstack([points, np.zeros((len(points), 1))]) if points.shape[1] == 1 else points


def cloud_static(cloud: dict[str, Any]) -> Figure:
    """Matplotlib picture of a cloud built by :func:`build_cloud`."""
    interior, cells = cloud["interior"], cloud["cells"]
    flat = interior.shape[1] == 2
    fig: Any = (
        plot_point_cloud_2d(interior, cloud["label"])
        if flat
        else plot_point_cloud_3d(interior, cloud["label"])
    )
    axes = fig.axes[0]
    axes.collections[0].set_label(INTERIOR_LABEL)
    if cells is not None:
        columns = [cells[:, j] for j in range(cells.shape[1])]
        axes.scatter(*columns, s=10, color=CATEGORICAL_LIGHT[1], alpha=0.8, label=CELL_LABEL)
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, frameon=False)
    return fig  # type: ignore[no-any-return]


def cloud_interactive(cloud: dict[str, Any]) -> go.Figure:
    """Plotly picture of a cloud built by :func:`build_cloud`."""
    interior, cells = cloud["interior"], cloud["cells"]
    if interior.shape[1] == 3:
        fig = cloud_figure(interior, cloud["label"])
        fig.data[0].name = INTERIOR_LABEL
        if cells is not None:
            marker = {"size": 3, "color": CATEGORICAL_LIGHT[1], "opacity": 0.85}
            fig.add_trace(
                go.Scatter3d(
                    x=cells[:, 0],
                    y=cells[:, 1],
                    z=cells[:, 2],
                    mode="markers",
                    marker=marker,
                    name=CELL_LABEL,
                )
            )
    else:
        marker = {"size": 5, "color": CATEGORICAL_LIGHT[0], "opacity": 0.7}
        fig = go.Figure(
            go.Scatter(x=interior[:, 0], y=interior[:, 1], mode="markers", marker=marker, name=INTERIOR_LABEL)
        )
        if cells is not None:
            marker = {"size": 5, "color": CATEGORICAL_LIGHT[1], "opacity": 0.85}
            fig.add_trace(
                go.Scatter(x=cells[:, 0], y=cells[:, 1], mode="markers", marker=marker, name=CELL_LABEL)
            )
        fig.update_layout(template=plotly_template(), margin={"l": 40, "r": 10, "t": 40, "b": 60})
        with_disclaimer(fig, cloud["label"])
    fig.update_layout(showlegend=True)
    return fig


def display_bundle(obj: Any) -> dict[str, Any]:
    """A ``display_data`` output for an Output widget: PNG for matplotlib, plotly JSON and HTML, or HTML."""
    if isinstance(obj, Figure):
        buffer = io.BytesIO()
        obj.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        plt.close(obj)
        data: dict[str, Any] = {
            "image/png": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "text/plain": "static figure",
        }
    elif isinstance(obj, go.Figure):
        data = {
            "application/vnd.plotly.v1+json": json.loads(obj.to_json()),
            "text/html": obj.to_html(full_html=False, include_plotlyjs="cdn"),
            "text/plain": "interactive figure",
        }
    else:
        data = {"text/html": str(obj), "text/plain": "dashboard output"}
    return {"output_type": "display_data", "data": data, "metadata": {}}


def short(value: Any, limit: int = 120) -> str:
    """Text of a value, cut to ``limit`` characters with a visible ellipsis."""
    text = str(value)
    return text if len(text) <= limit else text[: limit - 4] + " ..."


def html_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    """A small HTML table of the given columns; every cell is escaped."""
    cell = f"border:1px solid {HAIRLINE};padding:3px 8px;text-align:left"
    head = "".join(
        f'<th style="{cell};background:{INK};color:{PAPER}">{html.escape(c)}</th>' for c in columns
    )
    body = "".join(
        "<tr>"
        + "".join(f'<td style="{cell}">{html.escape(short(row.get(c, "")))}</td>' for c in columns)
        + "</tr>"
        for row in rows
    )
    return f'<table style="border-collapse:collapse;font-size:13px"><tr>{head}</tr>{body}</table>'


def validation_rows(
    params: AmplituhedronParams, Z: Any, samples: dict[str, Any], mode: str
) -> list[dict[str, Any]]:
    """Positivity and membership checks of the current samples, one row per check.

    Every row has the keys ``check``, ``passed`` (``True``, ``False`` or ``None`` when the check
    does not apply), ``status`` and ``detail``.
    """
    exact_C, exact_Y = samples["exact_C"][:VALIDATION_SAMPLES], samples["exact_Y"][:VALIDATION_SAMPLES]
    scope = f"{len(exact_C)} of {len(samples['exact_C'])} samples"
    rows: list[dict[str, Any]] = [
        {
            "check": "external data Z has positive maximal minors",
            "passed": is_positive_data(Z),
            "status": "exact",
            "detail": f"{params.n} x {params.ambient_dim} matrix",
        }
    ]
    if mode == "exact":
        positive = all(classify(C) is Positivity.TOTALLY_POSITIVE for C in exact_C)
        full = all(rank(Y) == params.k for Y in exact_Y)
        status = "exact"
    else:
        positive = bool(np.all(is_positive_batch(samples["C"][: len(exact_C)])))
        full = all(int(np.linalg.matrix_rank(Y)) == params.k for Y in samples["Y"][: len(exact_Y)])
        status = "numeric"
    rows.append(
        {
            "check": "sampled matrices C are totally positive",
            "passed": positive,
            "status": status,
            "detail": scope,
        }
    )
    rows.append(
        {"check": "images Y = C Z have full rank k", "passed": full, "status": status, "detail": scope}
    )
    if params.m in (1, 2, 4):
        label = membership_report(exact_Y[0], Z, params.m).status.value
        inside = all(in_interior(Y, Z, params.m) for Y in exact_Y)
        rows.append(
            {"check": "images pass the sign-flip test", "passed": inside, "status": label, "detail": scope}
        )
    else:
        rows.append(
            {
                "check": "images pass the sign-flip test",
                "passed": None,
                "status": "not available",
                "detail": f"the sign-flip test covers m = 1, 2, 4, not m = {params.m}",
            }
        )
    return rows


def experiment_config(task: str, p: dict[str, Any]) -> ExperimentConfig:
    """The configuration of a dashboard run of ``task`` with the control values ``p``."""
    algorithm = "default"
    if task == "cell_census":
        parameters: dict[str, Any] = {"k": p["k"], "n": p["n"]}
    elif task == "form_independence":
        parameters = {"n": p["n"], "m": p["m"], "points": min(p["count"], MAX_FORM_POINTS)}
        algorithm = p["data"]
    else:
        parameters = {"k": p["k"], "n": p["n"], "count": p["count"]}
    return ExperimentConfig(
        f"dashboard-{task}", task, parameters, p["seed"], p["precision_digits"], algorithm
    )


def report_text(
    banner: str, p: dict[str, Any], record: ExperimentRecord | None, validation: Sequence[dict[str, Any]]
) -> str:
    """Markdown report of the parameters, the last run and the last validation."""
    lines = ["# Dashboard report", "", f"> {banner}", "", "## Parameters", ""]
    lines += [f"- {key}: {value}" for key, value in p.items()]
    lines += ["", "## Last experiment", ""]
    if record is None:
        lines.append("No experiment has been run.")
    else:
        lines.append(f"- task: {record.config.task} (run {record.id}, status {record.status})")
        lines.append(
            f"- duration: {record.duration:.3f} s, configuration hash {record.config.config_hash()[:16]}"
        )
        lines += [f"- {key}: {short(value)}" for key, value in record.outputs.items()]
        lines += [f"- check {key}: {value}" for key, value in record.validation.items()]
    lines += ["", "## Validation", ""]
    if not validation:
        lines.append("No validation has been run.")
    for row in validation:
        lines.append(f"- {row['check']}: {row['passed']} [{row['status']}] ({row['detail']})")
    return "\n".join(lines) + "\n"
