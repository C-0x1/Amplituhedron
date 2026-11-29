"""Tests of the science routes: membership, polygon forms, MHV amplitudes and benchmarks."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from amplituhedron.server.app import create_app

IMAGE = [[-5, -20, -70, -254], [13, 39, 129, 453]]


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_membership_of_an_image_is_inside_with_status_theorem(client):
    body = client.post("/v1/tree/membership", json={"n": 5, "k": 2, "m": 2, "Y": {"rows": IMAGE}}).json()
    assert body["ok"] is True
    assert body["result"]["inside"] is True
    assert body["status"] == "theorem"


def test_membership_with_a_wrong_shape_is_rejected(client):
    response = client.post("/v1/tree/membership", json={"n": 5, "k": 2, "m": 2, "Y": {"rows": [[1, 2]]}})
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_polygon_value_is_exact_and_inside(client):
    body = client.post(
        "/v1/forms/polygon",
        json={"points": [[0, 0], [1, 1], [2, 4], [3, 9], [4, 16]], "at": [2, 5]},
    ).json()
    assert body["ok"] is True
    assert body["result"]["value"] == "4"
    assert body["result"]["inside"] is True


def test_clockwise_polygon_is_rejected_with_ok_false(client):
    response = client.post(
        "/v1/forms/polygon", json={"points": [[0, 0], [0, 1], [1, 1], [1, 0]], "at": [0, 0]}
    )
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_mhv_amplitude_is_exact_and_reproducible(client):
    first = client.post("/v1/amplitudes/mhv", json={"n": 4, "i": 1, "j": 2, "seed": 3}).json()
    second = client.post("/v1/amplitudes/mhv", json={"n": 4, "i": 1, "j": 2, "seed": 3}).json()
    assert first["ok"] is True and first["status"] == "exact"
    assert first["result"]["value"] == second["result"]["value"]


def test_mhv_rejects_equal_labels(client):
    response = client.post("/v1/amplitudes/mhv", json={"n": 4, "i": 2, "j": 2})
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_benchmarks_are_listed_and_one_can_be_recomputed(client):
    listing = client.get("/v1/benchmarks").json()
    assert listing["ok"] is True and listing["result"]
    key = listing["result"][0]["key"]
    run = client.get("/v1/benchmarks", params={"key": key}).json()
    assert run["ok"] is True
    assert run["result"]["key"] == key
    assert "passed" in run["result"]


def test_an_unknown_benchmark_is_rejected(client):
    response = client.get("/v1/benchmarks", params={"key": "no-such-benchmark"})
    assert response.status_code == 422
    assert response.json()["ok"] is False
