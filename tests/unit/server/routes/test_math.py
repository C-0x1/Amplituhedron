"""Tests of the Grassmannian and positroid routes."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from amplituhedron.server.app import create_app

EXAMPLE = [[1, 0, -1, -2], [0, 1, 3, 4]]


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_cell_count_for_gr_2_4_is_33(client):
    body = client.get("/v1/cells/count", params={"k": 2, "n": 4}).json()
    assert body["ok"] is True
    assert body["result"]["count"] == 33
    assert body["status"] == "exact"


def test_classify_the_example_matrix(client):
    body = client.post("/v1/grassmannian/classify", json={"rows": EXAMPLE}).json()
    assert body["ok"] is True
    assert body["result"]["classification"] == "totally-positive"
    assert body["result"]["k"] == 2 and body["result"]["n"] == 4


def test_minors_are_exact_strings(client):
    body = client.post("/v1/grassmannian/minors", json={"rows": [["1/2", 0], [0, "3/4"]]}).json()
    assert body["ok"] is True
    assert body["result"]["minors"]["1,2"] == "3/8"


def test_an_invalid_matrix_is_rejected_with_ok_false(client):
    response = client.post("/v1/grassmannian/classify", json={"rows": [[1, 0], [1]]})
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_the_cell_of_a_totally_nonnegative_matrix(client):
    body = client.post("/v1/cells/of-matrix", json={"rows": EXAMPLE}).json()
    assert body["ok"] is True
    assert body["result"]["window"] == [3, 4, 5, 6]
    assert body["result"]["dimension"] == 4
    assert body["result"]["length"] == 0
    assert body["result"]["dimension"] >= 0


def test_the_cell_of_a_matrix_that_is_not_nonnegative_is_rejected(client):
    response = client.post("/v1/cells/of-matrix", json={"rows": [[1, 0, 0], [0, 1, -1]]})
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_too_many_minors_are_refused(client):
    rows = [[1 if i == j else 0 for j in range(20)] for i in range(10)]
    response = client.post("/v1/grassmannian/minors", json={"rows": rows})
    assert response.status_code == 422
    assert response.json()["ok"] is False


def test_count_rejects_k_larger_than_n(client):
    response = client.get("/v1/cells/count", params={"k": 5, "n": 2})
    assert response.status_code == 422
    assert response.json()["ok"] is False
