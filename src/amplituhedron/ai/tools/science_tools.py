"""Tools for canonical functions, amplitudes, cluster counts, benchmarks and the research catalogue.

Every value is exact and is returned as a "p/q" string, so that no rounding enters an answer. Each tool states
the status of its result: a theorem, an exact computation, or a conjecture taken from the catalogue.
"""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from typing import Any

from amplituhedron.ai.toolkit import MatrixInput, ScalarInput, exact_matrix, exact_scalar, fraction_text, tool
from amplituhedron.cluster.exploration import cluster_count as _cluster_count
from amplituhedron.core.status import Provenance, Result, Status
from amplituhedron.forms.amplituhedron_k1 import omega_k1
from amplituhedron.forms.amplituhedron_m2 import omega_m2
from amplituhedron.physics.benchmarks import run_benchmark
from amplituhedron.physics.berends_giele import gluon_amplitude
from amplituhedron.physics.kinematics import random_kinematics
from amplituhedron.physics.parke_taylor import mhv_amplitude
from amplituhedron.research.references import get_reference
from amplituhedron.research.theorems import get_statement

__all__ = [
    "canonical_function_k1",
    "canonical_function_m2",
    "cluster_count",
    "gluon_amplitude_value",
    "lookup_reference",
    "lookup_statement",
    "mhv_amplitude_value",
    "run_benchmark_by_key",
]

_STATEMENT_STATUS = {"theorem": Status.THEOREM, "conjecture": Status.CONJECTURAL}


def _plain(value: Any) -> Any:
    """Make nested results JSON-friendly: rationals become "p/q" strings, tuples become lists."""
    if isinstance(value, Fraction):
        return fraction_text(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


@tool()
def canonical_function_k1(Y: list[ScalarInput], Z: MatrixInput, ref: int | None = None) -> Result[str]:
    """Evaluate the canonical function of the cyclic polytope with vertices the rows of Z at the point Y.

    Parameters
    ----------
    Y
        The point, as a list of integers or "p/q" strings with one entry per column of Z.
    Z
        The vertices of the polytope as rows of integers or "p/q" strings, with positive ordered minors.
    ref
        Optional index of the reference vertex of the fan triangulation; the value does not depend on it.

    Returns
    -------
    str
        The value of the canonical function as a "p/q" string.
    """
    point = [exact_scalar(x) for x in Y]
    return omega_k1(point, exact_matrix(Z), ref).map(fraction_text)


@tool()
def canonical_function_m2(Y: MatrixInput, Z: MatrixInput) -> Result[str]:
    """Evaluate the canonical function of the m = 2 amplituhedron at the point Y = C Z.

    Parameters
    ----------
    Y
        The k x (k + 2) point as rows of integers or "p/q" strings.
    Z
        The n x (k + 2) matrix Z with positive ordered minors, as rows of integers or "p/q" strings.

    Returns
    -------
    str
        The value of the canonical function as a "p/q" string.
    """
    return omega_m2(exact_matrix(Y), exact_matrix(Z)).map(fraction_text)


@tool(status="exact")
def mhv_amplitude_value(n: int, i: int, j: int, seed: int = 0, order: list[int] | None = None) -> str:
    """Evaluate the MHV amplitude with negative helicities i and j at random rational kinematics.

    Parameters
    ----------
    n
        The number of massless particles, at least 4.
    i
        The first particle with negative helicity, 1-based.
    j
        The second particle with negative helicity, 1-based.
    seed
        Seed for the random rational kinematics; the same seed gives the same momenta.
    order
        Optional colour ordering of the particles, a permutation of 1..n.

    Returns
    -------
    str
        The amplitude as a "p/q" string, in the normalisation of the Parke-Taylor formula.
    """
    return fraction_text(mhv_amplitude(random_kinematics(n, seed), i, j, order))


@tool(status="exact")
def gluon_amplitude_value(helicities: list[int], seed: int = 0) -> str:
    """Evaluate a colour-ordered gluon amplitude at random rational kinematics by the Berends-Giele recursion.

    Parameters
    ----------
    helicities
        One helicity per particle, each +1 or -1; the number of particles is the length of this list.
    seed
        Seed for the random rational kinematics.

    Returns
    -------
    str
        The amplitude as a "p/q" string, in the normalisation of the recursion.
    """
    return fraction_text(gluon_amplitude(random_kinematics(len(helicities), seed), helicities))


@tool(status="exact")
def cluster_count(k: int, n: int, limit: int = 100000) -> int:
    """Count the clusters of the Grassmannian cluster algebra of Gr(k, n) by exploring mutations.

    Parameters
    ----------
    k
        The rank, with 0 < k < n.
    n
        The number of columns; only finite-type cases such as Gr(2, n) are accepted.
    limit
        The largest number of clusters the exploration may visit before it stops.

    Returns
    -------
    int
        The number of clusters found.
    """
    return _cluster_count(k, n, limit=limit)


@tool(status="exact")
def run_benchmark_by_key(key: str) -> Result[dict[str, Any]]:
    """Recompute one stored benchmark of the laboratory and compare it with its recorded value.

    Parameters
    ----------
    key
        The benchmark key, for example "pentagon-form" or "positroid-counts".

    Returns
    -------
    dict
        The key, the recomputed value, the expected value and whether they agree.
    """
    return run_benchmark(key).map(_plain)


@tool(status="exact")
def lookup_reference(key: str) -> dict[str, Any]:
    """Look up a bibliographic entry of the reference catalogue by its citation key.

    Parameters
    ----------
    key
        The citation key, for example "Postnikov2006".

    Returns
    -------
    dict
        Authors, title, venue, year, arXiv identifier, DOI and tags of the entry.
    """
    return _plain(asdict(get_reference(key)))


@tool()
def lookup_statement(ident: str) -> Result[dict[str, Any]]:
    """Look up a statement of the research catalogue: a definition, theorem, conjecture or algorithm.

    Parameters
    ----------
    ident
        The identifier of the statement, for example "def.positroid-cell".

    Returns
    -------
    dict
        The kind, name, statement, conditions, status, references and implementing functions. The
        result's status is theorem or conjectural, following the catalogue.
    """
    statement = get_statement(ident)
    provenance = Provenance(
        _STATEMENT_STATUS[statement.status], "research catalogue", references=tuple(statement.references)
    )
    return Result(_plain(asdict(statement)), provenance)
