"""Expression clustering: structural features of small algebraic expressions, k-means and nearest neighbours.

Expressions are parsed with the Python parser and walked by hand, so nothing is evaluated. Only integer
constants, names, the operators ``+ - * /``, powers with a small non-negative integer exponent, and unary
signs are accepted. The features are structural counts, so two expressions of the same shape but different
coefficients land close together. k-means is implemented with numpy only.

Examples
--------
>>> expression_features("(x + 1) / (x**2 + 1)")["poles"]
1
>>> nearest_expressions("x**2", ["x**2 + 1", "1/(x - 1)", "x**3"], k=1)[0][0]
'x**3'
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.rng import make_rng

__all__ = ["FEATURE_NAMES", "Clustering", "cluster_expressions", "expression_features", "nearest_expressions"]
__features__ = ("AI54",)

FEATURE_NAMES: tuple[str, ...] = (
    "additions",
    "subtractions",
    "multiplications",
    "divisions",
    "powers",
    "negations",
    "variables",
    "degree",
    "denominator_degree",
    "poles",
)
_MAX_EXPONENT = 20


@dataclass(frozen=True)
class Clustering:
    """The result of :func:`cluster_expressions`.

    Parameters
    ----------
    labels:
        Cluster index of each expression, numbered in order of first appearance.
    centroids:
        Cluster centres in standardised feature space.
    inertia:
        Sum of squared distances from each expression to its centre.
    iterations:
        Number of assignment passes until the labels stopped changing.
    feature_names:
        The features the centres refer to.
    """

    labels: tuple[int, ...]
    centroids: tuple[tuple[float, ...], ...]
    inertia: float
    iterations: int
    feature_names: tuple[str, ...] = FEATURE_NAMES


@dataclass
class _Tally:
    counts: dict[str, int]
    names: set[str]
    denominators: set[str]


def _walk(node: ast.AST, tally: _Tally) -> tuple[int, int]:
    """Return (numerator degree, denominator degree) as upper bounds for the expression."""
    if isinstance(node, ast.Expression):
        return _walk(node.body, tally)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValidationError("expression constants must be integers")
        return (0, 0)
    if isinstance(node, ast.Name):
        tally.names.add(node.id)
        return (1, 0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        if isinstance(node.op, ast.USub):
            tally.counts["negations"] += 1
        return _walk(node.operand, tally)
    if isinstance(node, ast.BinOp):
        return _walk_binop(node, tally)
    raise ValidationError(f"unsupported syntax in expression: {type(node).__name__}")


def _walk_binop(node: ast.BinOp, tally: _Tally) -> tuple[int, int]:
    op = node.op
    if isinstance(op, ast.Pow):
        exponent = node.right
        if not (isinstance(exponent, ast.Constant) and isinstance(exponent.value, int)):
            raise ValidationError("powers need an integer constant exponent")
        if not 0 <= exponent.value <= _MAX_EXPONENT:
            raise ValidationError(f"exponents must be between 0 and {_MAX_EXPONENT}")
        tally.counts["powers"] += 1
        numerator, denominator = _walk(node.left, tally)
        return (numerator * exponent.value, denominator * exponent.value)
    left = _walk(node.left, tally)
    right = _walk(node.right, tally)
    if isinstance(op, ast.Add | ast.Sub):
        tally.counts["additions" if isinstance(op, ast.Add) else "subtractions"] += 1
        return (max(left[0] + right[1], right[0] + left[1]), left[1] + right[1])
    if isinstance(op, ast.Mult):
        tally.counts["multiplications"] += 1
        return (left[0] + right[0], left[1] + right[1])
    if isinstance(op, ast.Div):
        tally.counts["divisions"] += 1
        if any(isinstance(sub, ast.Name) for sub in ast.walk(node.right)):
            tally.denominators.add(ast.dump(node.right))
        return (left[0] + right[1], left[1] + right[0])
    raise ValidationError(f"unsupported operator {type(op).__name__}")


def expression_features(expr: object) -> dict[str, int]:
    """Structural features of an expression written in Python syntax.

    Parameters
    ----------
    expr:
        The expression text, for example ``"x**2 + 1"`` or ``"1/(x - 1)"``.

    Returns
    -------
    dict
        Counts of each operation, the number of variables, the numerator and denominator degree (upper bounds
        when terms could cancel), and the number of distinct non-constant denominators (poles).

    Raises
    ------
    ValidationError
        If the text is not in the supported syntax.

    Examples
    --------
    >>> features = expression_features("x*y + 2")
    >>> features["additions"], features["multiplications"], features["variables"]
    (1, 1, 2)
    """
    text = str(expr).strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValidationError(f"not a valid expression: {text!r}") from exc
    tally = _Tally(counts=dict.fromkeys(FEATURE_NAMES, 0), names=set(), denominators=set())
    numerator, denominator = _walk(tree, tally)
    tally.counts["variables"] = len(tally.names)
    tally.counts["degree"] = numerator
    tally.counts["denominator_degree"] = denominator
    tally.counts["poles"] = len(tally.denominators)
    return {name: tally.counts[name] for name in FEATURE_NAMES}


def _matrix(exprs: Sequence[object]) -> np.ndarray:
    return np.array(
        [[expression_features(expr)[name] for name in FEATURE_NAMES] for expr in exprs], dtype=float
    )


def _standardise(matrix: np.ndarray, reference: np.ndarray) -> np.ndarray:
    mean = reference.mean(axis=0)
    spread = reference.std(axis=0)
    spread[spread == 0] = 1.0
    return (matrix - mean) / spread


def _kmeans_plus_plus(points: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = make_rng(seed)
    centres = [points[int(rng.integers(len(points)))]]
    for _ in range(1, k):
        nearest = np.min([((points - c) ** 2).sum(axis=1) for c in centres], axis=0)
        total = float(nearest.sum())
        index = (
            int(rng.integers(len(points))) if total <= 0 else int(rng.choice(len(points), p=nearest / total))
        )
        centres.append(points[index])
    return np.array(centres, dtype=float)


def cluster_expressions(
    exprs: Sequence[object], n_clusters: int, seed: int = 0, max_iterations: int = 100
) -> Clustering:
    """Group expressions into ``n_clusters`` by k-means on standardised structural features.

    Parameters
    ----------
    exprs:
        The expressions, as text.
    n_clusters:
        Number of clusters, between 1 and the number of expressions.
    seed:
        Seed for the k-means++ start; the same seed gives the same clustering.
    max_iterations:
        Upper bound on assignment passes.

    Raises
    ------
    ValidationError
        If there are no expressions, ``n_clusters`` is out of range, or an expression is unsupported.

    Examples
    --------
    >>> result = cluster_expressions(["x**2", "x + 1", "1/x", "1/(x + 2)"], 2, seed=0)
    >>> result.labels[0] == result.labels[1], result.labels[2] == result.labels[3]
    (True, True)
    """
    if not exprs:
        raise ValidationError("there are no expressions to cluster")
    if not 1 <= n_clusters <= len(exprs):
        raise ValidationError(f"n_clusters must be between 1 and {len(exprs)}, got {n_clusters}")
    if max_iterations < 1:
        raise ValidationError("max_iterations must be at least 1")
    matrix = _matrix(exprs)
    points = _standardise(matrix, matrix)
    centres = _kmeans_plus_plus(points, n_clusters, seed)
    labels = np.full(len(points), -1)
    distances = np.zeros((len(points), n_clusters))
    iterations = 0
    for _ in range(max_iterations):
        iterations += 1
        distances = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        assigned = distances.argmin(axis=1)
        if np.array_equal(assigned, labels):
            break
        labels = assigned
        for j in range(n_clusters):
            members = points[labels == j]
            if len(members):
                centres[j] = members.mean(axis=0)
            else:
                centres[j] = points[int(distances.min(axis=1).argmax())]
    inertia = float(((points - centres[labels]) ** 2).sum())
    order: dict[int, int] = {}
    for label in labels:
        order.setdefault(int(label), len(order))
    canonical = tuple(order[int(label)] for label in labels)
    return Clustering(
        labels=canonical,
        centroids=tuple(
            tuple(float(v) for v in centres[old]) for old in sorted(order, key=lambda o: order[o])
        ),
        inertia=inertia,
        iterations=iterations,
    )


def nearest_expressions(expr: object, pool: Sequence[object], k: int = 3) -> list[tuple[str, float]]:
    """The ``k`` expressions in ``pool`` closest to ``expr`` in standardised feature space.

    Standardisation uses the pool alone, so distances do not depend on ``expr``. Ties are broken by text.

    Returns
    -------
    list of (str, float)
        Expression text and Euclidean distance, nearest first.

    Raises
    ------
    ValidationError
        If the pool is empty, ``k`` is below 1, or an expression is unsupported.

    Examples
    --------
    >>> nearest_expressions("x**2 + 2", ["x**2 + 1", "1/(x - 1)"], k=1)[0][0]
    'x**2 + 1'
    """
    if not pool:
        raise ValidationError("the pool of expressions is empty")
    if k < 1:
        raise ValidationError("k must be at least 1")
    pool_matrix = _matrix(pool)
    target = _standardise(_matrix([expr]), pool_matrix)[0]
    scaled = _standardise(pool_matrix, pool_matrix)
    ranked = sorted(
        ((str(item), float(np.linalg.norm(row - target))) for item, row in zip(pool, scaled, strict=True)),
        key=lambda pair: (pair[1], pair[0]),
    )
    return ranked[:k]
