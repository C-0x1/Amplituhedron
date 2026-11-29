"""Private data for the overview figures: layer and status tables, module counts, the pentagon form."""

from __future__ import annotations

import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy

import amplituhedron
from amplituhedron.core.features import feature_status
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.status import Status
from amplituhedron.forms.adjoint import adjoint_polynomial, denominator
from amplituhedron.tree.external_data import moment_curve_data
from amplituhedron.tree.point_cloud import sample_images
from amplituhedron.tree.projections import apply, pca_projection

__all__: list[str] = []

# Layers from the top of the diagram to the bottom: (layer, ((sub-package, role), ...)).
LAYERS = (
    (
        "Interfaces",
        (
            ("sdk", "the Lab object"),
            ("cli", "command line"),
            ("server", "REST API"),
            ("ai", "assistant, tools, guardrails"),
        ),
    ),
    (
        "Research",
        (
            ("experiments", "runs, sweeps"),
            ("research", "theorems, reports"),
            ("viz", "figures, dashboard"),
            ("interop", "LaTeX, CAS"),
            ("plugins", "extensions"),
        ),
    ),
    (
        "Methods",
        (
            ("numerical", "precision, intervals, cross-checks"),
            ("algebraic", "ideals, Gröbner bases"),
            ("hpc", "batched and parallel kernels"),
        ),
    ),
    (
        "Forms and physics",
        (
            ("forms", "canonical forms, residues"),
            ("physics", "spinors, twistors, amplitudes"),
            ("integrals", "polylogarithms, symbols"),
        ),
    ),
    (
        "Geometry",
        (
            ("grassmannian", "minors, positivity"),
            ("positroids", "cells, posets, graphs"),
            ("tree", "Y = C Z, membership"),
            ("cluster", "quivers, mutation"),
        ),
    ),
    ("Foundation", (("core", "exact arithmetic, status labels, validation, configuration"),)),
)

# Steps of the pipeline: (title, description, status, modules).
STEPS = (
    (
        "1 · Positive matrix",
        "C in the positive Grassmannian:\nall maximal minors are positive",
        "exact",
        "grassmannian, positroids",
    ),
    (
        "2 · The map Y = C Z",
        "Z is positive external data;\nY is a point of the amplituhedron",
        "theorem",
        "tree",
    ),
    ("3 · Canonical form", "the unique form with logarithmic\npoles on the boundary only", "exact", "forms"),
    (
        "4 · Amplitude",
        "the form, evaluated on physical\nkinematics, is the tree amplitude",
        "theorem for k = 1",
        "physics",
    ),
)

# Meaning of each status label and an example of a result that carries it.
MEANINGS = {
    Status.THEOREM: (
        "Follows from a published theorem, applied within its hypotheses.",
        "membership for m = 2 by sign flips",
    ),
    Status.EXACT: (
        "Computed in exact rational arithmetic. No rounding is involved.",
        "maximal minors; canonical function of a polygon",
    ),
    Status.CERTIFIED: (
        "Numerical, with a rigorous enclosure of the error.",
        "positivity certified by interval arithmetic",
    ),
    Status.NUMERIC: (
        "Floating point or finite sampling, with no guarantee.",
        "validation of a tiling on sampled points",
    ),
    Status.EXPERIMENTAL: (
        "A heuristic method, or evidence from finitely many cases.",
        "boundary strata for n > k + m",
    ),
    Status.CONJECTURAL: (
        "Depends on a named statement that is not proved.",
        "membership for m = 4 by sign flips",
    ),
    Status.AI_UNVERIFIED: (
        "Text from a language model that no computation has checked.",
        "an assistant answer with no tool result",
    ),
}


def module_counts() -> dict[str, int]:
    """Number of public modules in each sub-package of the library, counted from the source tree."""
    root = Path(amplituhedron.__file__).parent
    folders = sorted(path for path in root.iterdir() if path.is_dir() and (path / "__init__.py").is_file())
    return {
        folder.name: sum(1 for path in folder.rglob("*.py") if not path.name.startswith("_"))
        for folder in folders
    }


def pentagon_form(resolution: int = 240) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Vertices of a pentagon, the logarithm of its canonical function on a grid, and the grid extent.

    The function is the adjoint divided by the product of the edge brackets, evaluated in floating
    point. Its absolute value is used, so that the picture can be clipped to the polygon afterwards.
    """
    data = moment_curve_data([-2, -1, 0, 1, 2], 3)
    vertices = np.array([[float(row[1]), float(row[2])] for row in data])
    adjoint = adjoint_polynomial(data)
    function = sympy.lambdify(adjoint.gens, adjoint.as_expr() / denominator(data), "numpy")
    extent = (-2.2, 2.2, -0.3, 4.3)
    grid_x, grid_y = np.meshgrid(
        np.linspace(extent[0], extent[1], resolution), np.linspace(extent[2], extent[3], resolution)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.log10(np.abs(function(grid_x, grid_y)))
    return vertices, np.clip(values, None, 3.0), extent


@lru_cache(maxsize=1)
def hero_cloud() -> np.ndarray:
    """The point cloud of the hero banners: 1500 sampled points of A(7, 2, 2) in two principal components."""
    params = AmplituhedronParams(n=7, k=2, m=2)
    external = moment_curve_data([Fraction(j, 3) for j in range(-3, 4)], 4)
    cloud = sample_images(params, external, 1500, seed=2026, method="wide")
    return np.asarray(apply(pca_projection(cloud["coords"], 2), cloud["coords"]))


def repository_counts() -> dict[str, int | None]:
    """Key numbers of the project, counted when called; ``None`` where the repository is not present.

    Modules and catalogue features come from the installed package. Test functions and notebooks are
    counted in the source tree, which exists in a checkout and not in an installed wheel.
    """
    from amplituhedron.viz.figures import registered_figures

    root = Path(amplituhedron.__file__).resolve().parents[2]
    tests, notebooks = root / "tests", root / "notebooks" / "src"
    features = feature_status()
    counted_tests = None
    if tests.is_dir():
        pattern = re.compile(r"^\s*def test_", flags=re.MULTILINE)
        counted_tests = sum(
            len(pattern.findall(path.read_text(encoding="utf-8"))) for path in tests.rglob("*.py")
        )
    return {
        "modules": sum(module_counts().values()),
        "test functions": counted_tests,
        "features": sum(feature["status"] == "implemented" for feature in features),
        "features in the catalogue": len(features),
        "notebooks": len(list(notebooks.glob("[0-9][0-9]_*.py"))) if notebooks.is_dir() else None,
        "figures": len(registered_figures()),
    }
