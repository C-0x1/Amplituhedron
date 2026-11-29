"""The FastAPI application.

``create_app()`` builds the application from every module of :mod:`amplituhedron.server.routes`
that defines ``make_router()``. Errors leave the API in one shape: ``{"ok": false, "error", "message"}``.
Invalid input gives status 422; a missing optional dependency gives 503.

``main()`` serves the application with uvicorn on ``127.0.0.1:8000``.

Examples
--------
::

    uvicorn amplituhedron.server.app:create_app --factory --port 8000
    # or, from the command line:
    python -m amplituhedron.server.app
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from amplituhedron import __version__
from amplituhedron._autoload import iter_module_files
from amplituhedron.core.errors import AmplituhedronError, OptionalDependencyError, require
from amplituhedron.server.schemas import error_body

if TYPE_CHECKING:
    from fastapi import FastAPI

__all__ = ["create_app", "main"]

_ROUTES_DIR = Path(__file__).resolve().parent / "routes"


def route_modules() -> list[str]:
    """The names of the route modules that define ``make_router()``, in a fixed order."""
    names = []
    for path in iter_module_files(_ROUTES_DIR):
        module = importlib.import_module(f"amplituhedron.server.routes.{path.stem}")
        if hasattr(module, "make_router"):
            names.append(path.stem)
    return names


def _summary(errors: Sequence[Any]) -> str:
    """One line describing validation errors: where each one is, and what is wrong."""
    parts = []
    for error in errors:
        where = ".".join(str(part) for part in error.get("loc", ()) if part != "body")
        parts.append(f"{where or 'body'}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts)


def create_app() -> FastAPI:
    """The application with every route module and the error handlers installed.

    Raises
    ------
    OptionalDependencyError
        If FastAPI is not installed; install the ``server`` extra.
    """
    require("fastapi", "server")
    from fastapi import FastAPI
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    app = FastAPI(
        title="Amplituhedron API",
        version=__version__,
        description="Exact positive-geometry computations, experiments and the laboratory assistant.",
    )

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request: Any, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content=error_body("invalid_request", _summary(exc.errors())))

    @app.exception_handler(AmplituhedronError)
    async def _engine_error(request: Any, exc: AmplituhedronError) -> JSONResponse:
        status = 503 if isinstance(exc, OptionalDependencyError) else 422
        return JSONResponse(status_code=status, content=error_body(type(exc).__name__, str(exc)))

    for name in route_modules():
        module = importlib.import_module(f"amplituhedron.server.routes.{name}")
        app.include_router(module.make_router())
    return app


def main() -> int:
    """Serve the application on ``127.0.0.1:8000`` until it is stopped."""
    uvicorn = require("uvicorn", "server")
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
