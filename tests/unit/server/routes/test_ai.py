"""Tests of the assistant routes, which use the offline mock provider."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from amplituhedron.server.app import create_app


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


@pytest.fixture(autouse=True)
def mock_provider(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "AMPLITUHEDRON_AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def test_ask_returns_a_labelled_answer(client):
    body = client.post("/v1/ai/ask", json={"question": "how many cells does Gr(2, 5) have?"}).json()
    assert body["ok"] is True
    assert body["status"] == "unverified"
    assert body["result"]["label"] == "unverified"
    assert body["result"]["provider"] == "mock"


def test_ask_rejects_an_empty_question(client):
    response = client.post("/v1/ai/ask", json={"question": ""})
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_models_lists_the_mock_model(client):
    body = client.get("/v1/ai/models").json()
    assert body["ok"] is True
    assert any(row["model"] == "mock-1" for row in body["result"])


def test_tools_lists_at_least_twenty_tools(client):
    body = client.get("/v1/ai/tools").json()
    assert body["ok"] is True
    assert len(body["result"]) >= 20
    assert all({"name", "description", "status", "parameters"} <= set(row) for row in body["result"])
