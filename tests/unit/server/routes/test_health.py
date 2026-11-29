"""Tests of the health and feature-catalogue routes."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from amplituhedron import __version__
from amplituhedron.server.app import create_app


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_health_is_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["result"] == {"status": "ok", "version": __version__}


def test_features_lists_the_catalogue(client):
    body = client.get("/v1/features").json()
    assert body["ok"] is True
    assert len(body["result"]) > 0
    assert {row["id"] for row in body["result"]} >= {"C3"}


def test_features_can_be_filtered_by_kind(client):
    rows = client.get("/v1/features", params={"kind": "ai"}).json()["result"]
    assert rows and all(row["kind"] == "ai" for row in rows)


def test_an_unknown_feature_kind_is_rejected_with_ok_false(client):
    response = client.get("/v1/features", params={"kind": "magic"})
    assert response.status_code == 422
    assert response.json()["ok"] is False
