"""Gallery figures: research tooling and the assistant layer (registry, sweeps, conjectures, guardrails)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _research_data as data
from amplituhedron.viz.palette import (
    CATEGORICAL_LIGHT,
    COBALT,
    FOAM,
    MUTED,
    SEQUENTIAL,
    TEXT,
    sequential_cmap,
)

__all__ = [
    "ai_architecture",
    "conjecture_lifecycle",
    "guardrail_flow",
    "registry_timeline",
    "sdk_surfaces",
    "sweep_heatmap",
]

Lines = tuple[tuple[str, str, str], ...]
MACHINE = "Times are measured when the figure is rendered; they depend on the machine and vary between runs."


@figure(
    "registry_timeline",
    "Experiments in a registry over time",
    "Eleven experiments of three kinds run one after the other and stored in a registry, drawn as bars on "
    "a time axis. Each record keeps its configuration, seed, outputs, environment and duration, so it "
    "can be run again and compared.",
    "Eleven labelled rows, each with one short horizontal bar placed along a time axis, in three colours.",
)
def registry_timeline() -> Figure:
    """Experiments in a registry over time."""
    fig = cv.canvas()
    rows = data.registry_runs()
    tasks = list(dict.fromkeys(row["task"] for row in rows))
    done = sum(row["status"] == "done" for row in rows)
    title = (
        f"{len(rows)} experiments of {len(tasks)} kinds in one registry; {done} finished and can be re-run"
    )
    cv.heading(
        fig, title, "One row for each stored record. A bar starts when the run started and lasts as long."
    )
    ax = cv.panel(fig, (3.2, 1.2, 5.2, 3.95))
    for index, row in enumerate(rows):
        y = len(rows) - 1 - index
        colour = CATEGORICAL_LIGHT[tasks.index(row["task"])]
        ax.barh(y, row["duration"] * 1e3, left=row["start"] * 1e3, height=0.55, color=colour, linewidth=0)
    names = [f"{row['task'].replace('_', ' ')} · {row['label']}" for row in rows]
    ax.set_yticks(range(len(rows)), names[::-1], color=TEXT, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("milliseconds after the first run started")
    ax.grid(axis="y", visible=False)
    lines: Lines = (
        ("A record stores", TEXT, "bold"),
        ("the configuration and its hash", TEXT, "normal"),
        ("the seed", TEXT, "normal"),
        ("outputs and validation", TEXT, "normal"),
        ("versions of the environment", TEXT, "normal"),
        ("start, finish and duration", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("The registry is one SQLite file. Records", MUTED, "normal"),
        ("can be found by task, exported as JSON", MUTED, "normal"),
        ("lines and reproduced from their own data.", MUTED, "normal"),
    )
    cv.column(fig, 8.75, 4.75, lines, step=0.32)
    cv.note(fig, MACHINE)
    return fig


@figure(
    "sweep_heatmap",
    "A parameter sweep as a heat map",
    "The number of positroid cells of the positive Grassmannian Gr(k, n) for k from 1 to 3 and n from 4 to "
    "8, from a sweep of fifteen stored experiments. Colour shows the logarithm of the count and each "
    "tile carries the exact number.",
    "A grid of three rows and five columns of tiles, darker towards the lower right, with a number in each.",
)
def sweep_heatmap() -> Figure:
    """A parameter sweep as a heat map."""
    fig = cv.canvas()
    sweep = data.census_sweep()
    ks, ns, totals = sweep["ks"], sweep["ns"], sweep["totals"]
    counts = np.array([[totals[(k, n)] for n in ns] for k in ks], dtype=float)
    k_max, n_max = max(totals, key=lambda key: totals[key])
    span = f"from {int(counts.min())} cells to {int(counts.max())} cells at Gr({k_max}, {n_max})"
    cv.heading(
        fig,
        f"A sweep of {len(totals)} runs: {span}",
        "Number of positroid cells of Gr(k, n). Colour is log₁₀ of the count; the number is exact.",
    )
    ax = cv.panel(fig, (1.2, 1.45, 6.6, 3.6))
    logs = np.log10(counts)
    image = ax.imshow(logs, cmap=sequential_cmap(), aspect="auto")
    for r, k in enumerate(ks):
        for c, n in enumerate(ns):
            colour = FOAM if logs[r, c] > (logs.min() + logs.max()) / 2 else TEXT
            ax.text(c, r, str(totals[(k, n)]), fontsize=11, color=colour, ha="center", va="center")
    ax.set_xticks(range(len(ns)), [str(n) for n in ns])
    ax.set_yticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("n")
    ax.set_ylabel("k")
    ax.set_xticks(np.arange(-0.5, len(ns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ks)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=fig.get_facecolor(), linewidth=2.0)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    scale = fig.colorbar(image, cax=cv.panel(fig, (8.0, 1.65, 0.16, 3.2)))
    scale.set_label("log₁₀ of the number of cells", color=MUTED)
    scale.outline.set_visible(False)
    symmetric = all(totals[(k, n)] == totals[(n - k, n)] for k, n in totals if (n - k, n) in totals)
    lines: Lines = (
        ("The sweep", TEXT, "bold"),
        (f"{len(totals)} runs, {sweep['done']} finished", TEXT, "normal"),
        ("one configuration per tile", TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"cells(k, n) = cells(n − k, n): {'yes' if symmetric else 'no'}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("A sweep is a list of records,", MUTED, "normal"),
        ("so it can be tabulated, stored", MUTED, "normal"),
        ("and compared like a single run.", MUTED, "normal"),
    )
    cv.column(fig, 9.25, 4.75, lines)
    cv.note(
        fig, "The symmetry is checked on the pairs of tiles that both lie in the grid. Each count is exact."
    )
    return fig


@figure(
    "conjecture_lifecycle",
    "Life cycle of a conjecture",
    "The four states of a conjecture in the conjecture notebook and the moves between them: open, "
    "supported by a test, refuted by a counterexample, or proved elsewhere with a reference. Three "
    "conjectures taken through the notebook are listed with the path each followed.",
    "Four labelled boxes joined by arrows above a list of three statements with their paths.",
)
def conjecture_lifecycle() -> Figure:
    """Life cycle of a conjecture: open, supported, refuted, proved elsewhere."""
    fig = cv.canvas()
    cases = data.conjecture_cases()
    refused = all(cases["refused"].values())
    title = "A conjecture can be supported, refuted or proved elsewhere; testing never makes it a theorem"
    cv.heading(
        fig, title, "States and moves of the conjecture notebook, with three conjectures it processed."
    )
    ax = cv.inches(fig)
    spots = {
        "open": (0.9, 4.0),
        "supported": (4.5, 4.75),
        "refuted": (4.5, 3.25),
        "proved-elsewhere": (8.4, 4.75),
    }
    notes = {
        "open": "recorded with a falsifier",
        "supported": "survived a test; not a proof",
        "refuted": "a counterexample is stored",
        "proved-elsewhere": "a reference key is attached",
    }
    for index, status in enumerate(cases["statuses"]):
        x, y = spots[status]
        cv.titled_card(ax, (x, y, 2.6, 0.78), status, notes[status], accent=SEQUENTIAL[min(index + 1, 4)])
    moves = (
        ((3.5, 4.55), (4.5, 5.05), (3.95, 5.02), "test: holds", "right"),
        ((3.5, 4.25), (4.5, 3.75), (3.95, 3.82), "test: fails", "right"),
        ((5.8, 4.75), (5.8, 4.03), (5.95, 4.39), "a later test fails", "left"),
        ((7.1, 5.14), (8.4, 5.14), (7.75, 5.3), "mark proved", "center"),
    )
    for start, end, (x, y), text, side in moves:
        cv.arrow(ax, start, end)
        cv.label(ax, x, y, text, size=8.5, ha=side)
    cv.label(ax, 0.9, 2.55, "Three conjectures, as processed when this figure was rendered", 10.5, "bold")
    for row, case in enumerate(cases["rows"]):
        y = 2.15 - 0.42 * row
        point = case["point"]
        detail = f"counterexample at n = {point['n']}" if point else f"{case['checked']} points checked"
        cv.label(ax, 0.9, y, case["statement"])
        cv.label(ax, 5.6, y, " → ".join(case["path"]))
        cv.label(ax, 9.3, y, detail, size=9, colour=MUTED)
    cv.note(
        fig,
        "Refused by the notebook: marking a refuted conjecture as proved, and the status 'theorem'. Both "
        f"refusals were observed: {'yes' if refused else 'no'}.",
    )
    return fig


@figure(
    "ai_architecture",
    "The assistant layer",
    "The assistant layer from the provider to the user: five providers behind one client, twenty-three "
    "tools that call the exact engines, guardrails that grade every answer, and sixty-six assistant "
    "features built on top.",
    "Five horizontal bands of labelled tiles stacked from providers at the top to features at the bottom.",
)
def ai_architecture() -> Figure:
    """The AI layer: providers, client, tools, guardrails, copilots."""
    fig = cv.canvas()
    layers = data.assistant_layers()
    tools = sum(layers["tools"].values())
    counts = f"{len(layers['providers'])} providers, one client, {tools} exact tools"
    title = f"{counts}, {len(layers['labels'])} answer labels, {layers['features']} features"
    cv.heading(
        fig, title, "Every answer passes through the guardrails before it reaches a feature or a user."
    )
    ax = cv.inches(fig)
    left, right, top, row, gap = 1.85, 11.5, 5.6, 0.92, 0.12
    for index, (band, tiles) in enumerate(data.assistant_bands()):
        y = top - (index + 1) * row
        cv.label(ax, left - 0.25, y + (row - gap) / 2, band, size=10.5, ha="right")
        width = (right - left - gap * (len(tiles) - 1)) / len(tiles)
        crowded = len(tiles) > 5
        for position, (name, body) in enumerate(tiles):
            x = left + position * (width + gap)
            cv.card(ax, x, y, width, row - gap)
            cv.bar(ax, x + 0.09, y + 0.12, 0.06, row - gap - 0.24, SEQUENTIAL[min(index, 4)])
            text = cv.wrap(name, 16 if crowded else 22)
            cv.label(ax, x + 0.24, y + 0.52, text, 8.0 if crowded else 9.5, "bold", linespacing=1.05)
            cv.label(ax, x + 0.24, y + 0.2, body, size=7.5, colour=MUTED)
    cv.arrow(ax, (0.55, top - 0.1), (0.55, top - 5 * row + 0.05))
    flow = "request, then graded answer"
    cv.label(ax, 0.37, top - 2.5 * row, flow, size=8.5, colour=MUTED, ha="center", rotation=90)
    cv.note(
        fig,
        f"Counts are read from the package at render time. {layers['implemented']} of {layers['features']} "
        "assistant features declare an implementing module. The mock provider needs no key and no network.",
    )
    return fig


@figure(
    "guardrail_flow",
    "Verification-first guardrails",
    "How an assistant answer is graded: the model may call tools, the tools compute exactly, and the "
    "answer is labelled verified only when every number in it was returned by a tool in the same "
    "exchange. Three scripted conversations show the outcome, including a correct answer that stays "
    "unverified.",
    "A row of five boxes joined by arrows above a table of three example answers with their labels.",
)
def guardrail_flow() -> Figure:
    """Verification-first guardrail flow."""
    fig = cv.canvas()
    examples = data.guardrail_examples()
    verified = sum(example["label"] == "verified-by-computation" for example in examples)
    share = f"{verified} of {len(examples)} answers"
    title = f"Being right is not enough: {share} is verified, the one a tool computed"
    cv.heading(
        fig,
        title,
        "One question, three scripted conversations of the offline mock, graded by the guardrails.",
    )
    ax = cv.inches(fig)
    steps = (
        ("Question", "in plain words"),
        ("Model", "may call tools"),
        ("Tools", "exact, with a status"),
        ("Check", "numbers and citations"),
        ("Label", "attached to the answer"),
    )
    width, gap, y = 1.86, 0.36, 4.35
    for index, (name, body) in enumerate(steps):
        x = 0.55 + index * (width + gap)
        cv.titled_card(ax, (x, y, width, 0.8), name, body, accent=SEQUENTIAL[min(index, 4)])
        if index:
            cv.arrow(ax, (x - gap + 0.03, y + 0.4), (x - 0.03, y + 0.4))
    cv.label(ax, 0.55, 3.72, f"“{data.QUESTION}”", style="italic")
    for x, text in ((0.55, "what the model did"), (4.0, "its answer"), (7.0, "label"), (9.6, "warning")):
        cv.label(ax, x, 3.2, text, size=9, colour=MUTED)
    for row, example in enumerate(examples):
        base = 2.75 - 0.55 * row
        good = example["label"] == "verified-by-computation"
        face = COBALT if good else "#FFFFFF"
        warning = example["warnings"][0] if example["warnings"] else "none"
        warning = warning.replace("numbers without supporting computation", "unsupported")
        cv.label(ax, 0.55, base, example["behaviour"], size=9.5)
        cv.label(ax, 4.0, base, example["text"], size=9.5)
        ax.scatter([7.07], [base], s=46, facecolors=face, edgecolors=COBALT, linewidths=1.5)
        cv.label(ax, 7.25, base, example["label"], size=9.5, weight="bold" if good else "normal")
        cv.label(ax, 9.6, base, warning, size=9, colour=MUTED)
    cv.note(
        fig,
        "Filled circle: verified by computation. The third answer is correct and stays unverified, because "
        "no tool computed it. Matching is coarse: every number in the answer must appear in a tool result.",
    )
    return fig


@figure(
    "sdk_surfaces",
    "Five interfaces to one library",
    "The same question, the number of cells of Gr(2, 5), asked through the Python SDK, the command line, "
    "the REST interface and the tool registry served over MCP. Each returns 131. The JavaScript client "
    "calls the REST route.",
    "Five cards, each with the name of an interface, an example call and the answer it returned.",
)
def sdk_surfaces() -> Figure:
    """Interfaces: Python SDK, CLI, REST, JavaScript, MCP."""
    fig = cv.canvas()
    rows = data.interface_answers()
    answers = [row["answer"] for row in rows if row["answer"] is not None]
    agreed = f"all answer {answers[0]}" if len(set(answers)) == 1 else "and they disagree"
    title = f"{len(rows)} interfaces, one library: {len(answers)} of them asked here, {agreed}"
    cv.heading(
        fig, title, "The number of positroid cells of Gr(2, 5), asked through each interface at render time."
    )
    ax = cv.inches(fig)
    top, height, gap = 5.25, 0.74, 0.12
    for index, row in enumerate(rows):
        y = top - (index + 1) * (height + gap)
        cv.titled_card(
            ax, (0.55, y, 10.9, height), row["name"], row["size"], accent=SEQUENTIAL[min(index, 4)]
        )
        cv.label(ax, 3.35, y + height / 2, row["call"], family="monospace")
        if row["answer"] is None:
            cv.label(ax, 11.25, y + height / 2, row["otherwise"], size=9.5, colour=MUTED, ha="right")
        else:
            cv.label(ax, 11.25, y + height / 2, str(row["answer"]), size=15, weight="bold", ha="right")
    cv.note(
        fig,
        "REST is called through the in-process test client and the MCP answer comes from the tool registry "
        "that the server dispatches to. No network, model or key is involved. Status of the count: exact.",
    )
    return fig
