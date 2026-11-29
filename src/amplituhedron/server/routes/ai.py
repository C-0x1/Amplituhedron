"""Assistant routes: ``POST /v1/ai/ask``, ``GET /v1/ai/models`` and ``GET /v1/ai/tools``.

Without a configured API key the offline mock provider answers, and every answer carries its label.
"""

from typing import TYPE_CHECKING, Any

__features__ = ("AI65",)

__all__ = ["make_router"]

if TYPE_CHECKING:
    from fastapi import APIRouter


def make_router() -> "APIRouter":
    """The router of the assistant routes."""
    from fastapi import APIRouter

    from amplituhedron.ai.ask import ask_laboratory
    from amplituhedron.ai.client import get_client
    from amplituhedron.ai.models import model_table
    from amplituhedron.ai.toolkit import registered_tools
    from amplituhedron.server.schemas import ApiResult, AskIn, ok_body

    router = APIRouter()

    @router.post("/v1/ai/ask", response_model=ApiResult, tags=["assistant"])
    def ask(request: AskIn) -> dict[str, Any]:
        answer = ask_laboratory(request.question, max_steps=request.max_steps)
        return ok_body(answer.to_dict(), status=answer.label.value)

    @router.get("/v1/ai/models", response_model=ApiResult, tags=["assistant"])
    def models() -> dict[str, Any]:
        return ok_body(model_table(get_client()))

    @router.get("/v1/ai/tools", response_model=ApiResult, tags=["assistant"])
    def tools() -> dict[str, Any]:
        rows = [
            {
                "name": entry.name,
                "description": entry.description,
                "status": entry.status.value,
                "module": entry.module,
                "parameters": entry.parameters,
            }
            for _, entry in sorted(registered_tools().items())
        ]
        return ok_body(rows)

    return router
