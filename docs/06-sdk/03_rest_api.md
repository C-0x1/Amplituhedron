# REST API

The REST API exposes the laboratory over HTTP, so that a browser, a notebook on another machine or a program written in any language can ask for exact computations. Every route returns the same envelope: a flag that says whether the call succeeded, the result, the status label of the result and the references it rests on. The server is a thin layer over the functions of the library, so a route and the Python call with the same arguments give the same value.

## Running the server

The server needs the `server` extra, which provides the web framework and the server process. It listens on `127.0.0.1`, port `8000`, and it runs until it is stopped:

```bash
pip install -e ".[server]"
python -m amplituhedron.server.app
```

The application itself is built by `create_app`, and it can be tested without starting a process. The test client below sends requests to the application in memory:

```python
>>> from fastapi.testclient import TestClient
>>> from amplituhedron.server.app import create_app
>>> client = TestClient(create_app())
>>> client.get("/health").json()["result"]
{'status': 'ok', 'version': '0.1.0'}

```

## Routes

The routes are grouped by the part of the laboratory they serve. The health route reports that the server runs. The cell route counts the positroid cells of $\mathrm{Gr}(k,n)$ and takes its two integers as query parameters. The classification route takes a matrix as JSON rows and returns the sign classification of its minors:

```python
>>> client.get("/v1/cells/count", params={"k": 2, "n": 5}).json()["result"]
{'k': 2, 'n': 5, 'count': 131}
>>> body = {"rows": [[1, 0, -1, -2], [0, 1, 3, 4]]}
>>> client.post("/v1/grassmannian/classify", json=body).json()["result"]["classification"]
'totally-positive'

```

A route accepts only the method it declares. A `POST` to the cell route, which is a `GET` route, is refused with status 405, and a request that is missing a required field is refused with an error envelope:

```python
>>> client.post("/v1/cells/count", json={"k": 2, "n": 5}).status_code
405
>>> client.post("/v1/grassmannian/classify", json={}).json()["ok"]
False

```

The route modules are `health`, `math`, `science` and `ai`. The `ai` routes include the list of tools, so a client can see what the assistant may call.

## The envelope

A successful response has four fields. The `ok` field is `true`, the `result` holds the value, the `status` gives the label of the value, such as `exact` or `theorem`, and `references` lists the keys of the references it rests on:

```python
>>> reply = client.get("/v1/cells/count", params={"k": 2, "n": 5}).json()
>>> reply["ok"], reply["status"], reply["references"]
(True, 'exact', ['Postnikov2006'])

```

An error response has `ok` set to `false`, an error code and a message that names the field at fault.

## The OpenAPI document

The application describes itself with an OpenAPI document, which the framework builds from the routes. The repository keeps a copy of that document in `sdk/openapi.json`, and the two agree on the routes. The copy is what the JavaScript client and other generators read:

```python
>>> import json
>>> from pathlib import Path
>>> import amplituhedron
>>> root = Path(amplituhedron.__file__).resolve().parents[2]
>>> spec = json.loads((root / "sdk" / "openapi.json").read_text(encoding="utf-8"))
>>> spec["info"]["title"], spec["info"]["version"]
('Amplituhedron API', '0.1.0')
>>> sorted(spec["paths"]) == sorted(create_app().openapi()["paths"])
True

```

## Status

Each route wraps an exact computation or a labelled result, and the label that the route returns is the label of the function it calls. The envelope itself carries no mathematical statement. The API pages for this page are {doc}`server app <../api/generated/amplituhedron.server.app>` and {doc}`schemas <../api/generated/amplituhedron.server.schemas>`. The related notebook is `notebooks/11_visualization.ipynb`.
