"""Health and feature-catalogue routes: ``GET /health`` and ``GET /v1/features``."""

from typing import TYPE_CHECKING, Any

from amplituhedron import __version__
from amplituhedron.core.features import feature_status
from amplituhedron.server.schemas import ok_body

if TYPE_CHECKING:
    from fastapi import APIRouter

__all__ = ["make_router"]


def make_router() -> "APIRouter":
    """The router of the health and feature routes."""
    from fastapi import APIRouter, Query

    from amplituhedron.server.schemas import ApiResult

    router = APIRouter()

    @router.get("/health", response_model=ApiResult, summary="Liveness check", tags=["health"])
    def health() -> dict[str, Any]:
        return ok_body({"status": "ok", "version": __version__})

    @router.get("/v1/features", response_model=ApiResult, summary="The feature catalogue", tags=["health"])
    def features(
        kind: str | None = Query(default=None, pattern="^(core|research|ai)$", description="Feature kind."),
    ) -> dict[str, Any]:
        rows = feature_status()
        if kind is not None:
            rows = [row for row in rows if row["kind"] == kind]
        return ok_body(rows)

    return router
