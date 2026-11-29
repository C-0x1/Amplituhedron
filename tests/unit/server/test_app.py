"""Tests of the application factory, the route discovery and the OpenAPI document."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from amplituhedron import __version__
from amplituhedron.server.app import create_app, route_modules

ROOT = Path(__file__).resolve().parents[3]

EXPECTED_PATHS = {
    "/health",
    "/v1/features",
    "/v1/grassmannian/minors",
    "/v1/grassmannian/classify",
    "/v1/cells/of-matrix",
    "/v1/cells/count",
    "/v1/tree/membership",
    "/v1/forms/polygon",
    "/v1/amplitudes/mhv",
    "/v1/benchmarks",
    "/v1/ai/ask",
    "/v1/ai/models",
    "/v1/ai/tools",
}


@pytest.fixture(scope="module")
def app():
    return create_app()


def test_app_has_the_title_and_the_package_version(app):
    assert app.title == "Amplituhedron API"
    assert app.version == __version__


def test_route_discovery_finds_every_route_module():
    assert set(route_modules()) == {"ai", "health", "math", "science"}


def test_openapi_document_lists_every_route(app):
    document = app.openapi()
    assert set(document["paths"]) >= EXPECTED_PATHS


def test_an_invalid_body_gives_422_with_ok_false(app):
    response = TestClient(app).post("/v1/tree/membership", json={})
    body = response.json()
    assert response.status_code == 422
    assert body["ok"] is False
    assert body["error"] == "invalid_request"


def test_health_route_answers_through_the_application(app):
    body = TestClient(app).get("/health").json()
    assert body["ok"] is True
    assert body["result"]["status"] == "ok"


def test_the_committed_openapi_document_is_up_to_date():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_openapi.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
