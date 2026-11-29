"""Gallery figures: numerics and performance (precision, conditioning, scaling, validation, certificates)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _numerics_data as data
from amplituhedron.viz.palette import CATEGORICAL_LIGHT, COBALT, MUTED, SEQUENTIAL, TEXT

__all__ = ["certification", "conditioning", "crossval", "parallel", "precision_sweep", "scaling"]

Lines = tuple[tuple[str, str, str], ...]
MACHINE = "Times are measured when the figure is rendered; they depend on the machine and vary between runs."


def _power(value: float) -> str:
    """A power of ten written with a superscript exponent: ``10⁻⁴``."""
    exponent = str(round(float(np.log10(value)))).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"10{exponent}"


@figure(
    "precision_sweep",
    "Error against working precision for Hilbert determinants",
    "The relative error of the determinant of the Hilbert matrix of size 6, 8, 10 and 12 at working "
    "precisions from 10 to 60 decimal digits, against the exact rational value. Each extra row costs "
    "about one and a half digits of accuracy.",
    "Four parallel falling lines on a logarithmic vertical axis, the lines for larger matrices higher up.",
)
def precision_sweep() -> Figure:
    """Error against working precision for Hilbert determinants."""
    fig = cv.canvas()
    rows = data.precision_rows()
    lost = {}
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 4.0))
    for (n, sweep), shade in zip(rows.items(), SEQUENTIAL[1:], strict=False):
        digits = np.array([row["digits"] for row in sweep], dtype=float)
        errors = np.array([min(float(row["rel_error"]), 1.0) for row in sweep])
        ax.plot(digits, errors, color=shade, linewidth=1.6, marker="o", markersize=4)
        ax.text(digits[-1] + 1.0, errors[-1], f"n = {n}", fontsize=9.5, color=TEXT, va="center")
        resolved = errors < 0.5
        lost[n] = float(np.mean(digits[resolved] + np.log10(errors[resolved])))
    cv.vertical_marks(ax, [(15.95, "double precision")])
    ax.set_yscale("log")
    ax.set_xlim(8, 67)
    ax.set_xlabel("working precision (decimal digits)")
    ax.set_ylabel("relative error of the determinant")
    largest = max(lost)
    name = f"{largest} × {largest} Hilbert matrix"
    title = f"The determinant of the {name} loses {lost[largest]:.0f} digits to cancellation"
    cv.heading(fig, title, "Relative error against the exact rational determinant, for four sizes n.")
    table: list[tuple[str, str, str]] = [("Digits lost, on average", TEXT, "bold")]
    table.extend((f"n = {n}:   {value:.1f}", TEXT, "normal") for n, value in lost.items())
    table.extend(
        [
            ("", TEXT, "normal"),
            ("A result has about (precision − digits lost)", MUTED, "normal"),
            ("correct digits. Where that is negative the", MUTED, "normal"),
            ("computed determinant is noise.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 8.2, 4.75, tuple(table))
    cv.note(
        fig, "Errors of 1 or more are drawn at 1: no digit is correct there. Status: numeric against exact."
    )
    return fig


@figure(
    "conditioning",
    "Condition numbers of Hilbert matrices",
    "The condition number of the Hilbert matrix of size 2 to 14 on a logarithmic axis, computed with fifty "
    "digits. It grows by a constant factor for every extra row and passes the reciprocal of the "
    "double-precision unit roundoff at size 12.",
    "A straight rising line of points on a logarithmic axis, crossing a dashed horizontal line near its end.",
)
def conditioning() -> Figure:
    """Condition numbers of Hilbert matrices."""
    fig = cv.canvas()
    numbers = data.condition_numbers()
    sizes = np.array(sorted(numbers), dtype=float)
    values = np.array([numbers[int(n)] for n in sizes])
    slope = float(np.polyfit(sizes, np.log10(values), 1)[0])
    limit = 1.0 / data.EPSILON
    beyond = [int(n) for n, value in zip(sizes, values, strict=True) if value > limit]
    crossing = f"n = {beyond[0]}" if beyond else "no size shown"
    factor = f"{10**slope:.0f}"
    title = f"Each extra row multiplies the condition number by {factor}; double precision ends at {crossing}"
    cv.heading(
        fig, title, "Condition number of the n × n Hilbert matrix, from its exact entries with 50 digits."
    )
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 4.0))
    ax.plot(sizes, values, color=COBALT, linewidth=1.6, marker="o", markersize=5)
    ax.axhline(limit, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(sizes[0], limit * 2.5, "1 / ε for double precision", fontsize=9.5, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(1, float(values.max()) * 8)
    ax.set_xticks(sizes)
    ax.set_xlabel("size n")
    ax.set_ylabel("condition number")
    table: list[tuple[str, str, str]] = [("Selected values", TEXT, "bold")]
    table.extend((f"n = {int(n)}:   {numbers[int(n)]:.2e}", TEXT, "normal") for n in sizes[::3])
    table.extend(
        [
            ("", TEXT, "normal"),
            (f"fitted growth: a factor {10**slope:.1f} per row", TEXT, "normal"),
            ("", TEXT, "normal"),
            ("A relative error δ in the entries can", MUTED, "normal"),
            ("become κ δ in the solution of a linear", MUTED, "normal"),
            ("system. Above 1/ε nothing is left.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 8.2, 4.85, tuple(table), step=0.32)
    cv.note(
        fig,
        "ε = 2.2 × 10⁻¹⁶ is the spacing of double-precision numbers near 1. Above the dashed line a condition"
        " number computed in double precision is itself unreliable. Status: numeric.",
    )
    return fig


@figure(
    "scaling",
    "Runtime scaling of batched minors",
    "Wall time of computing all maximal minors of one hundred 3 by n matrices in one batched call, for n "
    "from 8 to 24, with a fitted power law. The number of minors, which grows like the cube of n, is "
    "drawn for comparison.",
    "Two rising lines of points on logarithmic axes, one for measured time and one for a count.",
)
def scaling() -> Figure:
    """Runtime scaling of batched minors with a fitted exponent."""
    fig = cv.canvas()
    study = data.minors_scaling()
    sizes = np.array(study["sizes"], dtype=float)
    seconds = np.array(study["seconds"])
    counts = np.array(study["counts"], dtype=float)
    measured, expected = study["exponent"], study["count_exponent"]
    title = (
        f"Batched minors: measured exponent {measured:.1f}; the number of minors grows with exponent "
        f"{expected:.1f}"
    )
    cv.heading(
        fig, title, "All maximal minors of 100 matrices of size 3 × n in one call. Both axes are logarithmic."
    )
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 4.0))
    scaled = counts * seconds[-1] / counts[-1]
    ax.plot(sizes, scaled, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), marker="s", markersize=3.5)
    ax.plot(sizes, seconds, color=COBALT, linewidth=1.8, marker="o", markersize=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(int(n)) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("n")
    ax.set_ylabel("wall time (seconds)")
    ax.text(sizes[1], seconds[1] * 1.9, "measured time", fontsize=9.5, color=TEXT, ha="right")
    ax.text(sizes[2], scaled[2] / 2.4, "number of minors, rescaled", fontsize=9.5, color=TEXT, ha="left")
    lines: Lines = (
        ("Fitted exponents", TEXT, "bold"),
        (f"wall time:   {measured:.2f}", TEXT, "normal"),
        (f"number of minors:   {expected:.2f}", TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"largest case: {int(counts[-1])} minors per matrix", TEXT, "normal"),
        (f"in {seconds[-1] * 1e3:.1f} ms for 100 matrices", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("An exponent near that of the count means", MUTED, "normal"),
        ("the kernel does work in proportion to the", MUTED, "normal"),
        ("number of minors and little else.", MUTED, "normal"),
    )
    cv.column(fig, 8.2, 4.85, lines, step=0.33)
    cv.note(fig, f"Best of five repeats for each size. {MACHINE}")
    return fig


@figure(
    "crossval",
    "Independent determinant algorithms compared",
    "Four determinant algorithms applied to integer Hilbert matrices of size 4 to 10. The two exact "
    "methods and the 50-digit method agree throughout. The double-precision method drifts away and "
    "leaves the tolerance of the comparison, which the cross-validation reports.",
    "Two plots: one line rising across a dashed tolerance line, and four lines of running times.",
)
def crossval() -> Figure:
    """Agreement and timing of independent determinant algorithms."""
    fig = cv.canvas()
    table = data.determinant_methods()
    sizes = sorted(table)
    methods = list(table[sizes[0]]["seconds"])
    failing = [n for n in sizes if not table[n]["agree"]]
    culprits = sorted(
        {name for n in failing for pair in table[n]["disagreements"] for name in pair if name == "numpy"}
    )
    first = f"from n = {failing[0]}" if failing else "at no size"
    who = "double precision" if culprits == ["numpy"] else "a method"
    title = f"Four determinant methods cross-checked: {who} leaves the tolerance {first}"
    cv.heading(
        fig,
        title,
        "Integer Hilbert matrices. Left: deviation from the exact determinant. Right: time. One legend.",
    )
    left = cv.panel(fig, (0.95, 1.2, 4.5, 3.75))
    for name, colour in zip(methods, CATEGORICAL_LIGHT, strict=False):
        deviations = [table[n]["deviation"].get(name, np.nan) for n in sizes]
        if max(deviations) > 0:
            left.plot(sizes, deviations, color=colour, linewidth=1.6, marker="o", markersize=4, label=name)
    left.axhline(data.TOLERANCE, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    left.text(sizes[0], data.TOLERANCE * 4, "tolerance 10⁻⁹", fontsize=9, color=TEXT)
    left.set_yscale("log")
    left.set_xlabel("size n")
    left.set_ylabel("relative deviation from the exact value")
    right = cv.panel(fig, (6.6, 1.2, 4.5, 3.75))
    for name, colour in zip(methods, CATEGORICAL_LIGHT, strict=False):
        times = [table[n]["seconds"][name] * 1e3 for n in sizes]
        right.plot(sizes, times, color=colour, linewidth=1.6, marker="o", markersize=4, label=name)
    right.set_yscale("log")
    right.set_xlabel("size n")
    right.set_ylabel("time (milliseconds)")
    cv.legend_row(right, len(methods), height=1.02)
    exact = [name for name in methods if all(table[n]["deviation"].get(name, 1.0) == 0 for n in sizes)]
    cv.note(
        fig,
        f"Deviation exactly zero, not drawn on the left: {', '.join(exact)}. A disagreement lowers the "
        f"status of the comparison from exact to numeric. {MACHINE}",
    )
    return fig


@figure(
    "parallel",
    "Serial against parallel wall time",
    "Wall time of a seeded sweep of exact computations run serially and with a pool of worker processes, "
    "for four numbers of tasks. Each task receives its own seed, so the parallel results are identical to "
    "the serial ones.",
    "Four pairs of bars of increasing height, one pair for each number of tasks.",
)
def parallel() -> Figure:
    """Serial against parallel wall time for a seeded sweep."""
    fig = cv.canvas()
    sweep = data.parallel_sweep()
    rows = sweep["rows"]
    identical = sum(row["equal"] for row in rows)
    title = (
        f"Same seeds, same results: {identical} of {len(rows)} parallel sweeps equal the serial sweep exactly"
    )
    cv.heading(
        fig,
        title,
        f"Wall time with {sweep['workers']} worker processes against one process. "
        f"This machine offers {sweep['available']} workers.",
    )
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 3.85))
    positions = np.arange(len(rows), dtype=float)
    serial = [row["serial"] for row in rows]
    forked = [row["parallel"] for row in rows]
    ax.bar(positions - 0.19, serial, width=0.34, color=CATEGORICAL_LIGHT[0], linewidth=0, label="serial")
    ax.bar(positions + 0.19, forked, width=0.34, color=CATEGORICAL_LIGHT[1], linewidth=0, label="parallel")
    for x, a, b in zip(positions, serial, forked, strict=True):
        ax.text(x - 0.19, a, f"{a * 1e3:.0f} ms", fontsize=8.5, color=TEXT, ha="center", va="bottom")
        ax.text(x + 0.19, b, f"{b * 1e3:.0f} ms", fontsize=8.5, color=TEXT, ha="center", va="bottom")
    ax.set_xticks(positions)
    ax.set_xticklabels([str(row["tasks"]) for row in rows])
    ax.set_xlabel("number of tasks in the sweep")
    ax.set_ylabel("wall time (seconds)")
    ax.set_ylim(0, max(serial + forked) * 1.15)
    ax.grid(axis="x", visible=False)
    cv.legend_row(ax, 2, height=1.0)
    table: list[tuple[str, str, str]] = [("Speed-up, serial ÷ parallel", TEXT, "bold")]
    table.extend(
        (f"{row['tasks']} tasks:   {row['serial'] / row['parallel']:.2f}", TEXT, "normal") for row in rows
    )
    table.extend(
        [
            ("", TEXT, "normal"),
            ("Starting processes costs time, so small", MUTED, "normal"),
            ("sweeps gain nothing. What is guaranteed is", MUTED, "normal"),
            ("the result: input order and seeds are kept.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 8.2, 4.75, tuple(table))
    cv.note(fig, f"Each task sums the maximal minors of 12 sampled positive matrices, exactly. {MACHINE}")
    return fig


@figure(
    "certification",
    "Interval certification against input uncertainty",
    "The number of sampled positive matrices, out of forty, whose positivity is certified by interval "
    "arithmetic when every entry is known only to a given relative error. All forty are positive in exact "
    "arithmetic; with growing uncertainty fewer can be certified and the rest are reported as undecided.",
    "A stack of two-coloured bars: the lower part shrinks from the full height to nothing from left to "
    "right.",
)
def certification() -> Figure:
    """Interval certification outcomes against input uncertainty."""
    fig = cv.canvas()
    outcome = data.certification_outcomes()
    errors, certified, count = outcome["errors"], np.array(outcome["certified"]), outcome["count"]
    half = next((error for error, good in zip(errors, certified, strict=True) if good <= count / 2), None)
    if half:
        start = f"From an entry error of {_power(half)}"
        title = f"{start}, intervals certify at most half of {count} positive matrices"
    else:
        title = f"Intervals certify more than half of {count} positive matrices at every entry error shown"
    cv.heading(
        fig, title, "3 × 6 matrices. Certified: every interval enclosure of a maximal minor excludes zero."
    )
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 3.85))
    positions = np.arange(len(errors))
    ax.bar(positions, certified, width=0.6, color=COBALT, linewidth=0, label="certified positive")
    ax.bar(
        positions,
        count - certified,
        bottom=certified,
        width=0.6,
        color="#C9D3E6",
        linewidth=0,
        label="undecided",
    )
    for x, good in zip(positions, certified, strict=True):
        ax.text(float(x), count + 0.6, str(int(good)), fontsize=9, color=TEXT, ha="center", va="bottom")
    ax.set_xticks(positions)
    ax.set_xticklabels([_power(error) for error in errors])
    ax.set_xlabel("relative error of every entry")
    ax.set_ylabel("matrices")
    ax.set_ylim(0, count * 1.12)
    ax.grid(axis="x", visible=False)
    cv.legend_row(ax, 2, height=1.0)
    lines: Lines = (
        ("What the outcomes mean", TEXT, "bold"),
        ("certified: positive for every matrix", TEXT, "normal"),
        ("    within the stated error (status certified)", TEXT, "normal"),
        ("undecided: an enclosure contains zero", TEXT, "normal"),
        ("    (status numeric); never 'negative'", TEXT, "normal"),
        ("", TEXT, "normal"),
        (f"positive in exact arithmetic: {outcome['exact_positive']} of {count}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("A certificate is sufficient, not necessary:", MUTED, "normal"),
        ("intervals treat every entry as independent", MUTED, "normal"),
        ("and so overestimate the error.", MUTED, "normal"),
    )
    cv.column(fig, 8.2, 4.95, lines, step=0.33)
    cv.note(
        fig, "The number above each bar counts the certified matrices. Samples are drawn with a fixed seed."
    )
    return fig
