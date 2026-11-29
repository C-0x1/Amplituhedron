"""Gallery figures: amplitudes (twistors, two recursions, soft limits, cross-ratios, R-invariants, loops)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from amplituhedron.viz.figures import figure
from amplituhedron.viz.gallery import _canvas as cv
from amplituhedron.viz.gallery import _physics_data as data
from amplituhedron.viz.palette import COBALT, INK, MUTED, SEQUENTIAL, TEXT, VERMILION, sequential_cmap

__all__ = ["cross_ratios", "one_loop_slice", "pt_vs_bg", "r_invariants", "soft_limit", "twistors"]

Lines = tuple[tuple[str, str, str], ...]


def _bracket(labels: tuple[int, ...]) -> str:
    return "[" + ", ".join(str(label) for label in labels) + "]"


@figure(
    "twistors",
    "A positive configuration of momentum twistors",
    "Eight momentum twistors on the moment curve, drawn in two coordinate projections. The configuration "
    "is positive: all 70 ordered four-brackets are positive, which is the positivity of external data "
    "that the amplituhedron requires.",
    "Two plots of eight numbered points joined in order, one on a parabola and one on a steeper curve.",
)
def twistors() -> Figure:
    """A positive momentum-twistor configuration in two projections."""
    fig = cv.canvas()
    n = 8
    Z, brackets = data.twistor_brackets(n)
    positive = sum(value > 0 for value in brackets)
    title = f"A positive configuration: all {positive} four-brackets of {n} momentum twistors are positive"
    cv.heading(fig, title, "The twistors Z = (1, t, t², t³) for t = 1, …, 8, joined in their cyclic order.")
    points = np.array([[float(value) for value in row] for row in Z])
    for left, column, ylabel in ((0.95, 2, "z₂ / z₀"), (4.85, 3, "z₃ / z₀")):
        ax = cv.panel(fig, (left, 1.55, 3.05, 3.6))
        xs, ys = points[:, 1] / points[:, 0], points[:, column] / points[:, 0]
        ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), color=MUTED, linewidth=1.0, zorder=1)
        ax.scatter(xs, ys, s=34, color=COBALT, zorder=3)
        for label, (x, y) in enumerate(zip(xs, ys, strict=True), start=1):
            ax.annotate(
                str(label), (x, y), xytext=(-9, 5), textcoords="offset points", fontsize=9.5, color=TEXT
            )
        ax.set_xlabel("z₁ / z₀")
        ax.set_ylabel(ylabel)
    lines: Lines = (
        ("Four-brackets ⟨i j k l⟩, i < j < k < l", TEXT, "bold"),
        (f"{len(brackets)} brackets, {positive} positive", TEXT, "normal"),
        (f"smallest {min(brackets)}, largest {max(brackets)}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("A bracket is a 4 × 4 determinant of", MUTED, "normal"),
        ("twistors. Positivity of all of them is", MUTED, "normal"),
        ("the condition on the external data Z.", MUTED, "normal"),
    )
    cv.column(fig, 8.55, 4.75, lines)
    cv.projection_note(fig, "two of the three chart coordinates of each twistor; each panel hides the third")
    return fig


@figure(
    "pt_vs_bg",
    "Parke-Taylor against Berends-Giele",
    "The MHV gluon amplitude at forty random kinematic points with four to eight particles, computed in "
    "two independent ways: the closed Parke-Taylor formula and the Berends-Giele recursion. In exact "
    "rational arithmetic the two values are equal at every point.",
    "A scatter plot with logarithmic axes whose points all lie on the diagonal, in five shades by particle "
    "number.",
)
def pt_vs_bg() -> Figure:
    """Parke-Taylor against Berends-Giele on random kinematics."""
    fig = cv.canvas()
    rows = data.mhv_comparison()
    equal = sum(recursion == formula for _, recursion, formula in rows)
    title = f"{len(rows)} kinematic points, {equal} exact agreements: Berends–Giele reproduces Parke–Taylor"
    cv.heading(fig, title, "Absolute value of the MHV amplitude A(1⁻, 2⁻, 3⁺, …, n⁺) from both methods.")
    ax = cv.panel(fig, (0.95, 1.2, 5.6, 4.0))
    ns = sorted({n for n, _, _ in rows})
    sizes = [abs(float(value)) for _, value, _ in rows]
    reach = (min(sizes) / 4, max(sizes) * 4)
    ax.plot(reach, reach, color=MUTED, linewidth=1.0, zorder=1)
    for n, shade in zip(ns, SEQUENTIAL, strict=True):
        xs = [abs(float(formula)) for m, _, formula in rows if m == n]
        ys = [abs(float(recursion)) for m, recursion, _ in rows if m == n]
        ax.scatter(
            xs, ys, s=38, color=shade, edgecolors="#FFFFFF", linewidths=0.6, zorder=3, label=f"n = {n}"
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*reach)
    ax.set_ylim(*reach)
    ax.set_xlabel("|A|, Parke–Taylor formula")
    ax.set_ylabel("|A|, Berends–Giele recursion")
    cv.legend_row(ax, len(ns), height=1.0)
    table: list[tuple[str, str, str]] = [("Exact agreements by particle number", TEXT, "bold")]
    for n in ns:
        group = [(recursion, formula) for m, recursion, formula in rows if m == n]
        agree = sum(recursion == formula for recursion, formula in group)
        table.append((f"n = {n}:   {agree} of {len(group)}", TEXT, "normal"))
    table.extend(
        [
            ("", TEXT, "normal"),
            ("The formula is one line; the recursion builds", MUTED, "normal"),
            ("the amplitude from off-shell currents. The two", MUTED, "normal"),
            ("share nothing but the kinematic point.", MUTED, "normal"),
        ]
    )
    cv.column(fig, 7.2, 4.75, tuple(table))
    cv.note(fig, "Equality is tested on exact rational numbers, not on the rounded values that are drawn.")
    return fig


@figure(
    "soft_limit",
    "Convergence of the soft limit",
    "The relative error of the soft theorem for a six-gluon NMHV amplitude as one gluon becomes soft, for "
    "three random kinematic configurations. The amplitude approaches the soft factor times the "
    "five-gluon amplitude; the error falls as a power of the soft scale.",
    "Three straight falling lines on logarithmic axes, with a dashed guide line of the same slope.",
)
def soft_limit() -> Figure:
    """Convergence of the soft limit."""
    fig = cv.canvas()
    scales, errors, status = data.soft_errors()
    xs = np.array([float(t) for t in scales])
    slopes = []
    ax = cv.panel(fig, (0.95, 1.2, 6.6, 4.0))
    for seed, values in errors.items():
        ys = np.array([float(value) for value in values])
        slopes.append(float(np.polyfit(np.log10(xs[-3:]), np.log10(ys[-3:]), 1)[0]))
        ax.plot(xs, ys, color=COBALT, linewidth=1.6, marker="o", markersize=4.5)
        ax.text(xs[-1] / 1.5, ys[-1], f"seed {seed}", fontsize=9.5, color=TEXT, ha="left", va="center")
    slope = float(np.mean(slopes))
    factor = round(10**slope)
    guide = 10.0 ** (np.log10(xs) * round(slope) + 1.0)
    ax.plot(xs, guide, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    power = str(round(slope)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    ax.text(xs[3], guide[3] / 9, f"guide: t{power}", fontsize=9.5, color=TEXT, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlim(xs[0] * 2, xs[-1] / 8)
    ax.set_xlabel("soft scale t  (softer to the right)")
    ax.set_ylabel("| A₆ / (S · A₅) − 1 |")
    title = f"Along a soft family, a ten times smaller t makes the soft theorem {factor} times more accurate"
    cv.heading(fig, title, "Six gluons with helicities (−, −, −, +, +, +); gluon 6 becomes soft.")
    lines: Lines = (
        ("Slope of each line at small t", TEXT, "bold"),
        *(
            (f"seed {seed}:   {value:.3f}", TEXT, "normal")
            for seed, value in zip(errors, slopes, strict=True)
        ),
        ("", TEXT, "normal"),
        (f"status of the convergence: {status.value}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Each ratio is an exact rational number.", MUTED, "normal"),
        ("That the ratios tend to 1 is read off", MUTED, "normal"),
        ("finitely many values of t.", MUTED, "normal"),
    )
    cv.column(fig, 8.2, 4.75, lines)
    cv.note(
        fig,
        "S is the leading soft factor of gluon 6. The family moves the twistor Z₆ to Z₅ + Z₁ + t Z₆.",
    )
    return fig


@figure(
    "cross_ratios",
    "Hexagon cross-ratios of positive kinematics",
    "The three dual-conformal cross-ratios u, v, w of six hundred sampled positive configurations of six "
    "momentum twistors. Every sample lies in the unit cube, and in every sample the three cross-ratios "
    "add up to less than one.",
    "A scatter plot filling a triangle below a dashed diagonal line, coloured by a third quantity.",
)
def cross_ratios() -> Figure:
    """Hexagon cross-ratios over sampled kinematics."""
    fig = cv.canvas()
    cloud = data.cross_ratio_cloud()
    total = cloud.sum(axis=1)
    below = int((total < 1).sum())
    unit = bool(((cloud > 0) & (cloud < 1)).all())
    title = f"In {below} of {len(cloud)} sampled positive configurations, u + v + w is less than 1"
    cv.heading(
        fig, title, "Hexagon cross-ratios of six positive momentum twistors. Colour is the third one, w."
    )
    ax = cv.panel(fig, (0.95, 1.0, 4.4, 4.4))
    marks = ax.scatter(
        cloud[:, 0], cloud[:, 1], c=cloud[:, 2], cmap=sequential_cmap(), s=13, vmin=0, vmax=1, linewidths=0
    )
    ax.plot([0, 1], [1, 0], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(0.53, 0.5, "u + v = 1", fontsize=9.5, color=TEXT, rotation=-45, ha="center", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    bar = cv.panel(fig, (5.6, 1.6, 0.16, 3.2))
    scale = fig.colorbar(marks, cax=bar)
    scale.set_label("w", color=MUTED)
    scale.outline.set_visible(False)
    lines: Lines = (
        ("On the sample", TEXT, "bold"),
        (f"all three in (0, 1): {'yes' if unit else 'no'}", TEXT, "normal"),
        (f"largest u + v + w: {total.max():.4f}", TEXT, "normal"),
        (f"smallest cross-ratio: {cloud.min():.4f}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("status: numeric (a finite sample)", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Each cross-ratio is a ratio of four-brackets,", MUTED, "normal"),
        ("so it is the same for every choice of basis", MUTED, "normal"),
        ("of twistor space.", MUTED, "normal"),
    )
    cv.column(fig, 7.0, 4.75, lines)
    cv.note(
        fig,
        "Samples are transposes of totally positive 4 × 6 matrices; the sampling law is not uniform, so "
        "density carries no meaning.",
    )
    return fig


def _waterfall(ax: Axes, terms: list[tuple[tuple[int, ...], Fraction]], unit: Fraction) -> None:
    """Horizontal bars, each starting where the previous one ends, in units of ``unit``."""
    running = Fraction(0)
    count = len(terms)
    reached = [0.0, 1.0]
    for slot, (_, term) in enumerate(terms):
        colour = COBALT if term > 0 else VERMILION
        row = count - 1 - slot
        ax.barh(row, float(term / unit), left=float(running / unit), height=0.55, color=colour, linewidth=0)
        running += term
        reached.append(float(running / unit))
        if slot < count - 1:
            ax.plot([float(running / unit)] * 2, [row - 0.28, row - 0.72], color=MUTED, linewidth=0.8)
        share = f"{float(term / unit):+.4f}".replace("-", "−")
        ax.text(1.03, row, share, transform=ax.get_yaxis_transform(), fontsize=8.5, color=TEXT, va="center")
    ax.axvline(1.0, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.axvline(0.0, color=MUTED, linewidth=0.8)
    pad = 0.07 * (max(reached) - min(reached))
    ax.set_xlim(min(reached) - pad, max(reached) + pad)
    ax.set_ylim(-0.6, count - 0.4)
    ax.set_yticks(range(count))
    ax.set_yticklabels([_bracket(labels) for labels, _ in terms][::-1], fontsize=8.5)
    ax.tick_params(axis="y", colors=TEXT, length=0)
    ax.grid(axis="y", visible=False)


@figure(
    "r_invariants",
    "R-invariants of the seven-point NMHV tree",
    "The seven-point NMHV tree amplitude as a sum of six R-invariants, written with reference label 1 and "
    "with reference label 2. The individual terms differ in size and sign, and both sums give the same "
    "exact value.",
    "Two panels of six horizontal bars that start where the previous bar ends; both end at the same line.",
)
def r_invariants() -> Figure:
    """Individual R-invariants and their sum for a seven-point NMHV tree."""
    fig = cv.canvas()
    first, tree = data.r_terms(0)
    second, _ = data.r_terms(1)
    equal = sum(term for _, term in first) == sum(term for _, term in second) == tree
    which = "whichever" if equal else "not for every"
    title = f"Six R-invariants add up to the seven-point tree, {which} label leads"
    cv.heading(
        fig,
        title,
        "Each bar starts where the previous one ends. Lengths, and the numbers on the right, are in units "
        "of the tree.",
    )
    for left, terms, name in ((1.45, first, "reference label 1"), (7.0, second, "reference label 2")):
        ax = cv.panel(fig, (left, 1.25, 3.5, 3.75))
        _waterfall(ax, terms, tree)
        ax.set_xlabel("running sum ÷ tree amplitude")
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", color=TEXT)
    cv.note(
        fig,
        f"Both sums equal the tree exactly: {'yes' if equal else 'no'}. Blue terms are positive, red terms "
        "negative; the dashed line is the tree. Y is the image of a positive matrix, a point inside the "
        "amplituhedron.",
    )
    return fig


@figure(
    "one_loop_slice",
    "A slice of the one-loop MHV integrand",
    "The five-point one-loop MHV integrand on a plane of lines AB through three lines inside the one-loop "
    "amplituhedron. Colour shows the logarithm of the integrand where the line is inside; there it is "
    "positive at every grid point, and it grows towards the boundary.",
    "An irregular coloured region on a blank background, light in the middle and dark along its border, "
    "with three marked points.",
)
def one_loop_slice() -> Figure:
    """A slice of the one-loop MHV integrand."""
    fig = cv.canvas()
    slice_ = data.loop_slice()
    values, inside = slice_["values"], slice_["inside"]
    positive = bool(np.nanmin(values) > 0)
    cells = int(inside.sum())
    verdict = "positive at every one" if positive else "not positive at every one"
    title = f"{cells} lines inside the one-loop amplituhedron: the integrand is {verdict}"
    cv.heading(
        fig, title, "Five points. Lines AB on the plane through three interior lines (the marked points)."
    )
    ax = cv.panel(fig, (0.95, 1.2, 6.3, 4.0))
    image = ax.imshow(
        np.log10(values), origin="lower", extent=slice_["window"], cmap=sequential_cmap(), aspect="auto"
    )
    xs, ys = zip(*slice_["anchors"], strict=True)
    ax.scatter(xs, ys, s=34, facecolors="#FFFFFF", edgecolors=INK, linewidths=1.3, zorder=4)
    ax.set_xlabel("s")
    ax.set_ylabel("t")
    ax.grid(False)
    bar = cv.panel(fig, (7.45, 1.6, 0.16, 3.2))
    scale = fig.colorbar(image, cax=bar)
    scale.set_label("log₁₀ of the integrand", color=MUTED)
    scale.outline.set_visible(False)
    lines: Lines = (
        ("On the grid", TEXT, "bold"),
        (f"{inside.size} lines tested, {cells} inside", TEXT, "normal"),
        (f"smallest value inside: {np.nanmin(values):.1f}", TEXT, "normal"),
        (f"largest value inside: {np.nanmax(values):.0f}", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Inside is decided by the sign-flip", MUTED, "normal"),
        ("test for k = 2, m = 2; the integrand", MUTED, "normal"),
        ("is the canonical function there.", MUTED, "normal"),
    )
    cv.column(fig, 8.75, 4.75, lines)
    cv.note(
        fig,
        "AB(s, t) = P₀ + s (P₁ − P₀) + t (P₂ − P₀) in chart coordinates. Values are exact, drawn as floats; "
        "positivity on a grid is numeric evidence. Blank: the line is outside.",
    )
    return fig
