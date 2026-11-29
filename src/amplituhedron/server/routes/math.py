"""Grassmannian and positroid routes: minors, classification, the cell of a matrix and cell counts."""

import math
from typing import TYPE_CHECKING, Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.grassmannian.minors import maximal_minors
from amplituhedron.grassmannian.positivity import positivity_report
from amplituhedron.positroids.enumeration import count_cells
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.server.schemas import ok_body

if TYPE_CHECKING:
    from fastapi import APIRouter

__all__ = ["make_router"]

_MAX_MINORS = 5000


def make_router() -> "APIRouter":
    """The router of the Grassmannian and positroid routes."""
    from fastapi import APIRouter, Query

    from amplituhedron.server.schemas import ApiResult, MatrixIn

    router = APIRouter()
    exact = Status.EXACT.value

    @router.post("/v1/grassmannian/minors", response_model=ApiResult, tags=["grassmannian"])
    def minors(matrix: MatrixIn) -> dict[str, Any]:
        rows = matrix.exact()
        count = math.comb(len(rows[0]), len(rows))
        if len(rows) > len(rows[0]) or count > _MAX_MINORS:
            raise ValidationError(f"at most {_MAX_MINORS} maximal minors are computed per request")
        return ok_body({"k": len(rows), "n": len(rows[0]), "minors": maximal_minors(rows)}, status=exact)

    @router.post("/v1/grassmannian/classify", response_model=ApiResult, tags=["grassmannian"])
    def classify(matrix: MatrixIn) -> dict[str, Any]:
        rows = matrix.exact()
        report = positivity_report(rows)
        result = {"classification": str(report.value["classification"]), "k": len(rows), "n": len(rows[0])}
        return ok_body(result, status=report.status.value, references=report.provenance.references)

    @router.post("/v1/cells/of-matrix", response_model=ApiResult, tags=["positroids"])
    def cell_of_matrix(matrix: MatrixIn) -> dict[str, Any]:
        cell = cell_of(matrix.exact())
        result = {
            "k": cell.k,
            "n": cell.n,
            "window": list(cell.values),
            "dimension": cell.dimension(),
            "length": cell.length(),
            "loops": list(cell.loops()),
            "coloops": list(cell.coloops()),
        }
        return ok_body(result, status=exact, references=("Postnikov2006",))

    @router.get("/v1/cells/count", response_model=ApiResult, tags=["positroids"])
    def cells_count(
        k: int = Query(ge=1, description="Rank k."),
        n: int = Query(ge=1, description="Number of columns n."),
    ) -> dict[str, Any]:
        return ok_body(
            {"k": k, "n": n, "count": count_cells(k, n)}, status=exact, references=("Postnikov2006",)
        )

    return router
